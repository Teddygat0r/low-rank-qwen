"""The plain CUDA kernel for guessed tokens (`cuda/check.cu`) against float64 and against one token at a time, on every
state. `test_guessing.py` runs it as the server does, with write-backs. Needs a GPU."""

import pytest
import torch
from test_cuda_decode import DIM, KEY_HEADS, SHAPES, exact_output, make_store

from lowrank_qwen import uneven

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")
pytest.importorskip("lowrank_qwen.sglang_states")


def guessing_store(store, tokens):
    """The same states, in the same memory, for checks of `tokens` tokens."""
    from lowrank_qwen.sglang_adaptive.guessing import GuessingStore

    table = (store.key_heads, store.value_dim, store.key_dim, store.columns, store.period, store.rule, store.int8)
    guessing = GuessingStore(store.pool, *table, tokens=tokens)
    guessing.totals.copy_(store.totals)
    return guessing


@pytest.mark.parametrize(
    "tokens, period, bias_dtype", [(4, 8, torch.bfloat16), (2, 8, torch.float32), (4, 4, torch.bfloat16)]
)
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
@pytest.mark.parametrize("shape", SHAPES)
def test_check_is_token_by_token(shape, int8, tokens, period, bias_dtype, monkeypatch):
    from lowrank_qwen.sglang_adaptive import cuda
    from lowrank_qwen.sglang_adaptive.cuda.decode import decode

    monkeypatch.setattr(cuda, "ENABLED", frozenset(["decode", "fold"]))
    heads, layers, _ = SHAPES[shape]
    generator = torch.Generator("cuda").manual_seed(period + tokens)

    def random(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    def draw(count):
        numbers = random(count, (2 * KEY_HEADS + heads) * DIM).bfloat16()
        return numbers, (2 * random(count, heads)).bfloat16(), (4 * random(count, heads)).bfloat16()

    single, slots, batch = make_store(shape, int8, period, random)
    A_log, dt_bias = torch.linspace(-8, 3, heads, device="cuda"), random(heads).to(bias_dtype)
    for row in range(period):  # full buffers
        single.position.fill_(row)
        for layer in range(layers):
            decode(single, layer, *draw(len(batch)), A_log, dt_bias, batch, random(len(batch), heads, DIM).bfloat16())

    # Every request has its own fill level. What lies beyond it must not matter. Some have no room for a check.
    store = guessing_store(single, tokens)
    filled = torch.randint(0, period - tokens + 2, (len(slots),), generator=generator, device="cuda", dtype=torch.int32)
    store.filled[slots.long()] = filled
    assert (filled + tokens > period).sum() > 3 and store.cuda
    states = store.expand(slice(0, layers), slots)
    single.pool, single.totals = store.pool.clone(), store.totals.clone()  # with the rows beyond marked as empty
    beyond = store.totals[:, slots.long()].isinf()  # [layers, requests, heads, period]
    rows = (store.buffer_rows[:, None] + store.slot_rows * slots[:, None].long())[..., None] + torch.arange(
        period, device="cuda"
    )
    store.pool.view(-1, store.row)[rows[beyond]] = float("nan")
    store.totals[:, slots.long()] = store.totals[:, slots.long()].masked_fill(beyond, float("nan"))
    pool, totals = store.pool.clone(), store.totals.clone()

    place = torch.full((single.pool.shape[1],), -1, device="cuda")
    place[slots.long()] = torch.arange(len(slots), device="cuda")
    here = batch >= 0
    order = place[batch[here].long()]  # of the requests in the batch, among `slots`
    room = filled[order] + tokens <= period
    new_rows = torch.zeros(*rows.shape, 2 * DIM, device="cuda")  # what float64 gives
    worst = {}  # largest errors of this kernel and of one token at a time, by size
    for layer in range(layers):
        inputs = [x.view(len(batch), tokens, -1) for x in draw(len(batch) * tokens)]
        out = torch.full((len(batch) * tokens, heads, DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
        store.check(layer, *(x.flatten(0, 1) for x in inputs), A_log, dt_bias, batch, out)
        out = out.view(len(batch), tokens, heads, DIM)
        assert (out[~here] == 0).all() and (out[here][~room] == 0).all() and out.isfinite().all()
        state = states[layer][order[room]].double()
        for t in range(tokens):
            token = [x[:, t].contiguous() for x in inputs]
            one_by_one = torch.zeros_like(out[:, t])
            for level in filled[order[room]].unique().tolist():
                chosen, part = batch.clone(), torch.empty_like(one_by_one)
                chosen[here] = torch.where(room & (filled[order] == level), batch[here], -1)
                single.position.fill_(level + t)
                decode(single, layer, *token, A_log, dt_bias, chosen, part)
                one_by_one += part
            mixed, a, b = (x[here][room].double() for x in token)
            exact, scale, log_decay = exact_output(state, mixed, a, b, A_log, dt_bias)
            keys, values = mixed.split([KEY_HEADS * DIM, KEY_HEADS * DIM, heads * DIM], dim=-1)[1:]
            key = keys.view(-1, KEY_HEADS, DIM).repeat_interleave(heads // KEY_HEADS, 1)
            key = key / (key.square().sum(-1, keepdim=True) + 1e-6).sqrt()
            state = state * log_decay.exp()[..., None, None]
            write = b.sigmoid()[..., None] * (values.view(-1, heads, DIM) - (state @ key[..., None])[..., 0])
            state = state + write[..., None] * key[..., None, :]
            new_rows[layer, order[room], :, filled[order[room]].long() + t] = torch.cat([write, key], -1).float()
            for size in store.columns[layer].unique().tolist():
                chosen = (store.columns[layer] == size).to("cuda")
                off, off_single = (
                    ((x[here][room].double() - exact).norm(dim=-1) / scale.clamp_min(1e-30))[:, chosen]
                    for x in (out[:, t], one_by_one)
                )
                worst[size] = tuple(map(max, worst.get(size, (0, 0)), (off.max().item(), off_single.max().item())))
    for size, (ours, theirs) in worst.items():
        print(f"size {size}: {ours:.5f}, one by one {theirs:.5f}", end="; ")
    # The same limit as for one token (`test_cuda_decode.py`), where it is mostly the output's own rounding to bfloat16.
    assert max(ours for ours, _ in worst.values()) < 3e-3, worst
    assert store.counts[0].item() == int((~room).sum()) * heads * layers

    # The new entries of `totals`; see `test_cuda_decode.py` for the limit, here once per token.
    new = torch.zeros_like(beyond)
    for t in range(tokens):
        new[:, order[room], :, filled[order[room]].long() + t] = True
    mine, theirs = (x.totals[:, slots.long()].double() for x in (store, single))
    allowed = 1e-6 + 1e-5 * theirs.abs() + tokens * 2**-23 * A_log.double().exp()[:, None]
    assert ((mine - theirs).abs() <= allowed)[new].all()
    # The new rows, rounded to bfloat16, or at random to one of the two next steps of int8 (126.5 to the largest number,
    # with a scale in bfloat16), but right on average.
    written, exact = store._read(rows[new]), new_rows[new]
    for name, half in ("left", slice(0, DIM)), ("right", slice(DIM, None)):
        off = (written - exact)[..., half] / exact[..., half].abs().amax(-1, keepdim=True)
        print(f"{name} off by {off.abs().max():.4f}, on average {off.mean().abs():.1e}", end="; ")
        # Half the last digit of bfloat16 is up to 2^-8 of a number.
        assert off.abs().max() <= 1.01 / (126 if int8 else 256)
        assert off.mean().abs() < 5e-5
    # Nothing else was touched.
    store.pool.view(-1, store.row)[rows[new]] = 0
    pool.view(-1, store.row)[rows[new]] = 0
    assert torch.equal(store.pool.view(torch.int16), pool.view(torch.int16))
    totals[:, slots.long()] = torch.where(new, store.totals[:, slots.long()], totals[:, slots.long()])
    assert torch.equal(store.totals.view(torch.int32), totals.view(torch.int32))

    # Some tokens are accepted, and then the buffers are closed for the write-back.
    before, last = store.filled.clone(), torch.randint(0, tokens, (len(batch),), generator=generator, device="cuda")
    store.accept(batch, last)
    assert store.counts[1].item() == 1
    before[batch[here].long()] += last[here].int() + 1
    assert torch.equal(store.filled, before)
    totals = store.totals.clone()
    store.cuda.close(store, slots[::2])
    closed = torch.arange(period, device="cuda") >= before[slots[::2].long()][:, None]
    part = totals[:, slots[::2].long()].masked_fill(closed[:, None], float("inf"))
    totals[:, slots[::2].long()] = part
    before[slots[::2].long()] = 0
    assert torch.equal(store.totals.view(torch.int32), totals.view(torch.int32)) and torch.equal(store.filled, before)


def test_layers_of_one_size(monkeypatch):
    """Layers with nothing but full-size, rank-16 or low-rank states, and a single request."""
    from lowrank_qwen.sglang_adaptive import cuda
    from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW
    from lowrank_qwen.sglang_adaptive.guessing import GuessingStore

    monkeypatch.setattr(cuda, "ENABLED", frozenset(["decode", "fold"]))
    torch.manual_seed(0)
    columns = torch.tensor([[size] * 32 for size in (uneven.DENSE, 16, 8, 4)])
    pool = torch.zeros(4, 3, 32, INT8_ROW, 73, device="cuda", dtype=torch.bfloat16)
    store = GuessingStore(pool, KEY_HEADS, DIM, DIM, columns, 8, int8=True, tokens=4)
    slot, zeros = torch.tensor([1], dtype=torch.int32, device="cuda"), torch.zeros(32, device="cuda")
    mixed, gate = torch.randn(4, 64 * DIM, device="cuda").bfloat16(), torch.zeros(4, 32, device="cuda").bfloat16()
    outputs = []
    for layer in range(4):
        outputs.append(torch.empty(4, 32, DIM, device="cuda").bfloat16())
        store.check(layer, mixed, gate, gate, zeros, zeros, slot, outputs[-1])
    # The states are all zero before the check, so it must not matter how they are stored.
    for out in outputs[1:]:
        assert (out - outputs[0]).abs().max() <= 0.01 * outputs[0].abs().max()
    assert store.counts[0].item() == 0
