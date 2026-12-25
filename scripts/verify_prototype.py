"""Prototype for docs/spec-dec.md: check several guessed tokens against our compressed states at once. (needs one GPU)

    sbatch -p background --time=00:03:00 slurm/python.sbatch scripts/verify_prototype.py --test
    sbatch -p background --time=00:03:00 slurm/python.sbatch scripts/verify_prototype.py --batch-sizes 32 256

A check appends a row per guessed token to every request's buffer, from the request's own `position` on, and returns the
outputs of all of them (`verify_prototype.cu`). Afterwards `position` moves on by the accepted tokens only; the rows
behind it do not count and are overwritten by the next check. All buffers are written back after every `period // tokens` checks.

`--test` compares this with taking only the accepted tokens, one by one, with the server's kernel and in float64.
Otherwise it prints milliseconds per check for the 24 linear-attention layers of Qwen3.5-4B, as recorded CUDA graphs.
"""

import argparse
import collections
import hashlib
import os
import time
from pathlib import Path

os.environ.setdefault("LOWRANK_QWEN_ADAPTIVE", "adaptive-u16-rebasis-bf16")
os.environ.setdefault("LOWRANK_QWEN_CUDA", "decode,fold")

import torch
from buffer_speed import delayed_store, int8_store, uneven_ranks
from race_kernels import DIM, HEADS, KEY_HEADS, LAYERS, SCALE

from lowrank_qwen import uneven
from lowrank_qwen.sglang_adaptive.cuda import decode as one_token
from lowrank_qwen.sglang_adaptive.cuda.launch import function, launch
from lowrank_qwen.sglang_adaptive.delayed import EMPTY

SOURCE = Path(__file__).with_suffix(".cu").resolve()
DECODE = Path(one_token.__file__).with_suffix(".cu").resolve()


class Guesses:
    """Checks of `tokens` tokens per request on the states of a `DelayedStore`."""

    def __init__(self, store, tokens: int):
        self.store, self.tokens = store, tokens
        self.position = torch.zeros(store.pool.shape[1], dtype=torch.int32, device="cuda")  # one per slot
        self.checks, self.plan = 0, one_token._plan(store)
        assert not any(others for _, others in self.plan)
        version = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:8]  # `launch.compiled` only knows its own folder
        defines = (f"INT8={int(store.int8)}", f"PERIOD={store.period}", f"HEADS={HEADS}", f"KEY_HEADS={KEY_HEADS}")
        defines += ("BIAS_BF16=0", f"TOKENS={tokens}", f'DECODE_CU="{DECODE}"', f"VERSION=0x{version}")
        self.kernel = function(str(SOURCE), "verify", defines)

    def verify(self, layer, mixed, a, b, A_log, dt_bias, slots, out):
        """All but `slots` `[requests]`, `A_log` and `dt_bias` have `requests * tokens` rows."""
        table, requests = self.plan[layer][0], len(slots)
        assert len(mixed) == requests * self.tokens and slots.dtype == torch.int32
        groups = requests * table.full + -(-requests * table.low // one_token.WARPS)
        launch(
            self.kernel, (groups, 1, 1), (32 * one_token.WARPS, 1, 1),
            *(mixed, a, b, A_log, dt_bias, out, self.store.pool, self.store.totals[layer], slots, self.position),
            *(SCALE, requests, table),
        )  # fmt: skip

    def commit(self, slots, accepted):
        """Keep the first `accepted` `[requests]` tokens of the last check. Shapes do not depend on the numbers."""
        self.position.index_add_(0, slots.clamp_min(0), torch.where(slots >= 0, accepted, 0))
        unused = torch.arange(self.store.period, device="cuda") >= self.position[:, None]
        self.store.totals.masked_fill_(unused[None, :, None], EMPTY)

    def write_back(self, slots):
        self.store.fold(slots)
        self.position.zero_()

    def after_check(self, slots, accepted):
        self.commit(slots, accepted)
        self.checks += 1
        if self.checks % (self.store.period // self.tokens) == 0:
            self.write_back(slots[slots >= 0])


def make_store(kind: str, batch: int, period: int):
    if kind == "int8":
        return int8_store(batch, 16, period)
    return delayed_store(batch, uneven_ranks(16, (4, 8)), period, "rebasis")


class Tokens:
    """Random inputs for `count` tokens of `batch` requests. With `directions`, a head's keys have only that many."""

    def __init__(self, batch: int, directions: int | None = None):
        self.batch = batch
        self.A_log, self.dt_bias = torch.randn(HEADS, device="cuda") - 3, torch.randn(HEADS, device="cuda")
        self.basis = None if directions is None else torch.randn(batch, KEY_HEADS, directions, DIM, device="cuda")

    def draw(self, count: int):
        """`mixed`, `a`, `b` `[batch * count, ...]`."""
        mixed = torch.randn(self.batch, count, 2 * KEY_HEADS + HEADS, DIM, device="cuda")
        if self.basis is not None:
            weights = torch.randn(self.batch, count, KEY_HEADS, 1, self.basis.shape[2], device="cuda")
            mixed[:, :, KEY_HEADS : 2 * KEY_HEADS] = (weights @ self.basis[:, None])[..., 0, :]
        a, b = torch.randn(2, self.batch * count, HEADS, device="cuda").bfloat16().unbind()
        return mixed.view(self.batch * count, -1).bfloat16(), a.contiguous(), b.contiguous()


def exact_step(state, mixed, a, b, A_log, dt_bias):
    """The recurrence in float64: the new `[requests, HEADS, DIM, DIM]` and the output."""
    q, k, v = mixed.double().view(len(mixed), -1, DIM).split([KEY_HEADS, KEY_HEADS, HEADS], dim=1)
    q, k = (
        (x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).repeat_interleave(HEADS // KEY_HEADS, 1) for x in (q, k)
    )
    decay = (-A_log.double().exp() * torch.nn.functional.softplus(a.double() + dt_bias)).exp()
    state = state * decay[..., None, None]
    write = b.double().sigmoid()[..., None] * (v - torch.einsum("bhvk,bhk->bhv", state, k))
    state = state + write[..., None] * k[:, :, None]
    return state, torch.einsum("bhvk,bhk->bhv", state, q) * SCALE


def distance(x, y) -> float:
    return ((x.double() - y.double()).norm() / y.double().norm()).item()


def test(kind: str, period: int, tokens: int, directions: int | None, checks: int = 24) -> None:
    """Distances of outputs and states, over `checks` checks with a random number of accepted tokens each."""
    torch.manual_seed(0)
    batch, layers = 24, (0, 9, 23)
    x = Tokens(batch, directions)
    slots = torch.randperm(batch, device="cuda", dtype=torch.int32) + 1
    present = torch.arange(batch, device="cuda") % 8 != 5
    slots = torch.where(present, slots, -1)  # some padding
    real = slots[present]
    # `again` does the same as `one_by_one`, but its write-backs round with other random numbers.
    guessing, (one_by_one, again) = (
        Guesses(make_store(kind, batch, period), tokens),
        (make_store(kind, batch, period) for _ in range(2)),
    )
    everything = slice(0, LAYERS)
    for store in (guessing.store, one_by_one, again):
        store.compress(everything, real, torch.zeros(LAYERS, len(real), HEADS, DIM, DIM, device="cuda"))
    exact = {layer: torch.zeros(batch, HEADS, DIM, DIM, dtype=torch.float64, device="cuda") for layer in layers}
    worst = collections.Counter()

    def note(what, value):
        worst[what] = max(worst[what], value)

    for _ in range(checks):
        accepted = torch.randint(1, tokens + 1, (batch,), device="cuda", dtype=torch.int32)
        taken = torch.arange(tokens, device="cuda") < accepted[:, None]  # [batch, tokens]
        for layer in layers:
            mixed, a, b = x.draw(tokens)
            out = torch.full((batch * tokens, HEADS, DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
            guessing.verify(layer, mixed, a, b, x.A_log, x.dt_bias, slots, out)
            assert (out.view(batch, tokens, -1)[~present] == 0).all() and out.isfinite().all()
            single, repeat, expected = torch.zeros_like(out), torch.zeros_like(out), torch.zeros_like(out).double()
            state = exact[layer]
            for t in range(tokens):
                rows = torch.arange(batch, device="cuda") * tokens + t
                inputs = (mixed[rows], a[rows], b[rows], x.A_log, x.dt_bias)
                # A rejected token is one of a missing request: its row stays empty.
                here = torch.where(taken[:, t], slots, -1)
                for store, outputs in ((one_by_one, single), (again, repeat)):
                    store.position.fill_(store.steps % period + t)
                    result = out.new_empty(batch, HEADS, DIM)
                    one_token.decode(store, layer, *inputs, here, result)
                    outputs[rows] = result
                state, expected[rows] = exact_step(state, *inputs)
                exact[layer] = torch.where((taken[:, t] & present)[:, None, None, None], state, exact[layer])
            kept = (taken & present[:, None]).flatten()
            note("output, to one by one", distance(out[kept], single[kept]))
            note("again, to one by one", distance(repeat[kept], single[kept]))
            note("output, to float64", distance(out[kept], expected[kept]))
            note("one by one, to float64", distance(single[kept], expected[kept]))
        guessing.commit(slots, accepted)
        one_by_one.steps += tokens
        again.steps += tokens
        for layer in layers:  # before the write-back
            mine, single, repeat = (
                store.expand(slice(layer, layer + 1), real) for store in (guessing.store, one_by_one, again)
            )
            note("state, to one by one", distance(mine, single))
            note("state again, to one by one", distance(repeat, single))
        guessing.checks += 1
        if guessing.checks % (period // tokens) == 0:
            guessing.write_back(real)
            one_by_one.fold(real)
            again.fold(real)
    name = f"{kind}, period {period}, {tokens} tokens, keys from {directions or 'any'} directions"
    print(f"{name}: " + ", ".join(f"{key} {value:.3%}" for key, value in worst.items()), flush=True)
    # Guessing may differ from one by one as much as that differs from itself with other random numbers.
    assert worst["output, to one by one"] < 1.25 * worst["again, to one by one"] + 0.005, worst
    assert worst["state, to one by one"] < 1.25 * worst["state again, to one by one"] + 0.005, worst
    assert worst["output, to float64"] < 1.05 * worst["one by one, to float64"] + 0.002, worst


def recorded(body):
    body()  # compiles
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    return graph


def milliseconds(run) -> float:
    def measure(repeats: int) -> float:
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(repeats):
            run()
        torch.cuda.synchronize()
        return (time.perf_counter() - started) / repeats * 1e3

    return measure(max(20, round(80 / measure(20))))


def speed(kind: str, batch: int, period: int, tokens: int) -> None:
    torch.manual_seed(0)
    x, store = Tokens(batch), make_store(kind, batch, period)
    guessing = Guesses(store, tokens)
    slots = torch.randperm(batch, device="cuda", dtype=torch.int32) + 1
    dense = torch.randn(LAYERS, 1, HEADS, DIM, DIM, device="cuda") * 0.9 ** torch.arange(DIM, device="cuda")
    for some in slots.split(16):
        store.compress(slice(0, LAYERS), some, dense.expand(-1, len(some), -1, -1, -1))
    inputs = (*x.draw(tokens), x.A_log, x.dt_bias, slots)
    out = torch.empty(batch * tokens, HEADS, DIM, dtype=torch.bfloat16, device="cuda")
    accepted = torch.full((batch,), tokens, dtype=torch.int32, device="cuda")

    def check():
        for layer in range(LAYERS):
            guessing.verify(layer, *inputs, out)

    graph, times = recorded(check), []
    for filled in range(0, period - tokens + 1, tokens):
        guessing.position.fill_(filled)
        times.append(milliseconds(graph.replay))
    guessing.position.zero_()
    keep = recorded(lambda: guessing.commit(slots, accepted))
    commit = milliseconds(keep.replay)

    def full_buffers():
        store.totals.copy_(-0.01 * torch.arange(1, period + 1, device="cuda"))

    fill = milliseconds(full_buffers)

    def fill_and_fold():
        full_buffers()
        store.fold(slots)

    fold = milliseconds(fill_and_fold) - fill
    single = [rows[:batch] for rows in inputs[:3]]

    def one():
        for layer in range(LAYERS):
            one_token.decode(store, layer, *single, *inputs[3:], out[:batch])

    graph, ones = recorded(one), []
    for filled in range(period):
        store.position.fill_(filled)
        ones.append(milliseconds(graph.replay))
    per_check = sum(times) / len(times) + commit + fold / len(times)
    print(
        f"{kind}, batch {batch}, period {period}, {tokens} tokens: {per_check:.3f} ms per check = read "
        f"{' '.join(f'{ms:.3f}' for ms in times)}, commit {commit:.3f}, write-back {fold:.3f} every {len(times)}; "
        f"one token: read {sum(ones) / period:.3f}, with write-back {(sum(ones) + fold) / period:.3f}",
        flush=True,
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 128, 256])
    parser.add_argument("--kinds", nargs="+", default=["int8", "bf16"], choices=["int8", "bf16"])
    args = parser.parse_args()
    assert uneven.DENSE * 2 == DIM
    for kind in args.kinds:
        for period, tokens in ((8, 4), (4, 4), (8, 2)):
            if args.test:
                for directions in (4, None):
                    test(kind, period, tokens, directions)
            else:
                for batch in args.batch_sizes:
                    speed(kind, batch, period, tokens)
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
