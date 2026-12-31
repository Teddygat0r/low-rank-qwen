"""KDA states in the server's format (`sglang_kda.store`) against exact arithmetic. Needs a GPU.

`LOWRANK_QWEN_CUDA=decode,fold` tests the CUDA kernels, and is needed for int8.
"""

import itertools
import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from lowrank_qwen import kda, uneven

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels need a GPU")
pytest.importorskip("lowrank_qwen.sglang_states")

DIM, LAYERS, SLOTS, WORDS = 128, 2, 24, 12
SIZES = {"uneven": [4, 8, 16, uneven.DENSE, 4, 8, 16, 4], "full": [DIM] * 8}
SIZES["12 heads"] = [uneven.DENSE, 16, 8, 4, 16, 16, 8, 16, 4, 16, 16, 8]  # of K3, if eight GPUs share it
FORMATS = {"fp32": torch.float32, "bf16": torch.bfloat16, "int8": torch.int8}


def make_store(random, heads, columns, average, period, dtype, gate_bound):
    """A store in `dtype` whose pool holds random numbers."""
    from lowrank_qwen.sglang_adaptive import cuda
    from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW
    from lowrank_qwen.sglang_kda.store import KdaStore

    int8 = dtype == torch.int8
    if int8 and cuda.ENABLED != {"decode", "fold"}:
        pytest.skip("int8 for KDA needs LOWRANK_QWEN_CUDA=decode,fold")
    rows = KdaStore.rows_of_slot(columns, average * heads, period, int8)
    pool = random(LAYERS, SLOTS, 1, INT8_ROW if int8 else 2 * DIM, rows).to(torch.bfloat16 if int8 else dtype)
    return KdaStore(pool, heads, DIM, DIM, columns, period, gate_bound, int8=int8)


class Tokens:
    """Random inputs of a layer, from a small vocabulary, with gates from almost nothing to almost everything.

    Many directions are then weak or empty and new keys nearly lie in the stored ones, as in real states.
    """

    def __init__(self, heads: int, gate_bound: float | None):
        self.generator = torch.Generator("cuda").manual_seed(heads)
        self.heads, self.gate_bound = heads, gate_bound
        self.keys, self.values = self.random(WORDS, heads, DIM), self.random(WORDS, heads, DIM)
        self.values *= 10 ** self.random(WORDS, heads, 1)
        # From heads that forget nothing for thousands of tokens to heads that forget at once, and as wide within a head.
        self.A_log = torch.linspace(-4, 2, heads, device="cuda")
        self.dt_bias = 2 * self.random(heads * DIM) - 1

    def random(self, *shape):
        return torch.randn(*shape, generator=self.generator, device="cuda")

    def draw(self, requests: int):
        """What the kernel gets, and what it means in float32: query, key, value, log gates, beta."""
        word = torch.randint(0, WORDS, (requests,), generator=self.generator, device="cuda")
        noise = 10 ** (-1 - 5 * torch.rand(requests, 1, 1, generator=self.generator, device="cuda"))
        shape = (requests, self.heads, DIM)
        q = self.random(*shape).bfloat16()
        k = (self.keys[word] + noise * self.random(*shape)).bfloat16()
        v = (self.values[word] + noise * self.random(*shape)).bfloat16()
        a, b = (2 * self.random(*shape)).bfloat16(), (6 * self.random(*shape[:2]) + 2).bfloat16()
        x, rate = a.float() + self.dt_bias.view(self.heads, DIM), self.A_log.exp()[:, None]
        if self.gate_bound is None:
            log_decay = -rate * F.softplus(x)
        else:
            log_decay = self.gate_bound * torch.sigmoid(rate * x)
        query, key = (y.float() / (y.float().square().sum(-1, keepdim=True) + 1e-6).sqrt() for y in (q, k))
        raw = torch.cat([y.flatten(1) for y in (q, k, v)], dim=1), a.flatten(1), b, self.A_log, self.dt_bias
        return raw, (query * DIM**-0.5, key, v.float(), log_decay, b.float().sigmoid())


def size_of(states):
    return states.double().flatten(-2).norm(dim=-1)


@pytest.mark.parametrize("gate_bound", [None, -5.0])
@pytest.mark.parametrize(
    "sizes, heads, dtype, period",
    [
        *itertools.product(["uneven"], [32, 96], ["fp32", "bf16"], [4, 8, 16]),
        *itertools.product(["full"], [8], ["fp32", "bf16"], [4, 8, 16]),
        *(("uneven", heads, "int8", 8) for heads in (16, 32, 96)),
        ("12 heads", 12, "int8", 8),
    ],
)
@pytest.mark.parametrize("passes_before", [None, 3])  # with a number: write back by the server's passes, as with --attn-dp-size
def test_kda_states_against_exact_arithmetic(sizes, heads, dtype, period, gate_bound, passes_before):
    dtype = FORMATS[dtype]
    if period == 16 and gate_bound is None:
        pytest.skip("the product of 16 gates without a lower bound leaves the range of float32")
    tokens = Tokens(heads, gate_bound)
    columns = torch.tensor(SIZES[sizes] * (heads // len(SIZES[sizes])))
    columns = torch.stack([columns, columns.flip(0)])
    store = make_store(tokens.random, heads, columns, DIM if sizes == "full" else 16, period, dtype, gate_bound)
    pool, untouched = store.pool, store.pool.clone()
    order = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(0)).to("cuda", torch.int32)
    slots, late, free = order[:12], order[12:18], order[18:].long()
    everything = slice(0, LAYERS)
    strengths = 0.8 ** torch.arange(DIM, device="cuda")

    def start(some):
        basis = torch.linalg.qr(tokens.random(DIM, DIM))[0]
        store.reset(some)
        store.compress(everything, some, (tokens.random(LAYERS, len(some), heads, DIM, DIM) * strengths) @ basis)

    start(slots)
    exactly = dtype == torch.float32
    tolerance = 2e-4 if exactly else 0.02
    largest, worst = size_of(store.expand(everything, slots)), 0.0
    for t in range(5 * period):
        if t == 2 * period + period // 2 - 1:  # some requests join halfway through a period
            start(late)
            slots = torch.cat([slots, late])
            largest = torch.cat([largest, size_of(store.expand(everything, late))], dim=1)
        batch = torch.cat([slots, slots.new_tensor([-1])])  # SGLang pads its batches with slot -1
        exact = store.expand(everything, slots)
        store.before_decode()
        for layer in range(LAYERS):
            raw, meaning = tokens.draw(len(batch))
            out = torch.full((len(batch), heads, DIM), float("nan"), dtype=pool.dtype, device="cuda")
            store.decode(layer, *raw, batch, out)
            assert out[-1].abs().max() == 0
            expected, exact[layer] = kda.dense_step(exact[layer], *(x[:-1] for x in meaning))
            # Relative to what a head can give at most: outputs may cancel.
            error = (out[:-1].float() - expected).norm(dim=-1) / (largest[layer] * DIM**-0.5 + expected.norm(dim=-1))
            worst = max(worst, error.max().item())
            assert error.max() < tolerance, f"output, token {t}, layer {layer}: {error.max()}"
        largest = torch.maximum(largest, size_of(exact))
        passes = t + 1 + (passes_before or 0)
        store.common_pass = None if passes_before is None else passes
        store.after_decode(slots)
        new = store.expand(everything, slots)
        lost = size_of(new.double() - exact) / largest
        if passes % period:  # tokens in the buffer are exact, up to the precision they are stored in
            assert lost.max() < tolerance, f"state, token {t}: {lost.max()}"
            continue
        assert (store.decays == 1).all() and not store.marks.any()
        # Relative to the largest state since the last fold, like the errors of the tokens.
        energy = torch.linalg.eigvalsh(exact.double().mT @ exact.double()).flip(-1).clamp_min(0)
        for size in columns.unique().tolist():
            chosen = (columns == size).nonzero(as_tuple=True)
            best = energy.transpose(1, 2)[chosen][..., size if size != uneven.DENSE else DIM :].sum(-1).sqrt()
            best = best / largest.transpose(1, 2)[chosen]
            extra = lost.transpose(1, 2)[chosen] - best
            print(f"token {t} size {size}: best {best.mean():.4f}, extra {extra.mean():.5f}, at most {extra.max():.4f}")
            # Rounding a state to bfloat16 costs 0.002, to int8 0.007: of 32 normal numbers the largest is about 2.3, which
            # makes a step 0.018, and rounding at random is off by 0.4 of that. The kernel finds the weakest directions
            # only nearly.
            assert extra.mean() < (0.001 if exactly else 0.01 if store.int8 else 0.004)  # false for NaN too
            assert extra.quantile(0.99) < 0.03 and extra.max() < 0.1
            if size in (DIM, uneven.DENSE):
                assert extra.max() < tolerance
        largest = size_of(new)
    print(f"outputs: at most {worst:.5f} off")
    assert torch.equal(pool[:, free].view(torch.uint8), untouched[:, free].view(torch.uint8))


def test_prompts_leave_the_shared_random_numbers_alone():
    """Every GPU has heads of other sizes, but all must pick the same tokens from the shared random numbers."""
    from lowrank_qwen.sglang_adaptive.delayed import pack_int8
    from lowrank_qwen.sglang_kda.store import KdaStore

    tokens, heads = Tokens(8, None), 8
    pool = tokens.random(LAYERS, SLOTS, heads, 2 * DIM, 16 + 8).bfloat16()
    store = KdaStore(pool, heads, DIM, DIM, torch.tensor([SIZES["uneven"]] * LAYERS), 8)
    slots = torch.arange(1, 5, device="cuda", dtype=torch.int32)
    before = torch.cuda.get_rng_state()
    store.compress(slice(0, LAYERS), slots, tokens.random(LAYERS, 4, heads, DIM, DIM))
    pack_int8(tokens.random(4, 2 * DIM))
    assert torch.equal(torch.cuda.get_rng_state(), before)


def test_a_continued_prompt_reads_the_buffer():
    """Prompts are expanded and compressed in groups of layers; the first group must not empty the other's buffers."""
    from lowrank_qwen.sglang_kda.store import KdaStore

    tokens, heads = Tokens(8, None), 8
    store = KdaStore(tokens.random(LAYERS, SLOTS, heads, 2 * DIM, 64 + 8), heads, DIM, DIM, torch.full((LAYERS, heads), 64), 8)
    slots = torch.arange(1, 5, device="cuda", dtype=torch.int32)
    store.reset(slots)
    store.compress(slice(0, LAYERS), slots, tokens.random(LAYERS, 4, heads, DIM, DIM))
    for _ in range(3):
        store.before_decode()
        for layer in range(LAYERS):
            raw, _ = tokens.draw(4)
            store.decode(layer, *raw, slots, torch.empty(4, heads, DIM, dtype=torch.bfloat16, device="cuda"))
        store.after_decode(slots)
    before = store.expand(slice(0, LAYERS), slots)
    for layer in range(LAYERS):
        store.compress(slice(layer, layer + 1), slots, store.expand(slice(layer, layer + 1), slots))
    torch.testing.assert_close(store.expand(slice(0, LAYERS), slots), before, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_weighted_cuts_lose_what_counts_least(dtype):
    """Cuts with weights are (nearly) the best ones after multiplying the states with the weights."""
    from lowrank_qwen.sglang_kda.store import KdaStore

    tokens, heads, period, everything = Tokens(16, None), 16, 8, slice(0, LAYERS)
    weights = [10 ** (-1.5 * torch.rand(LAYERS, heads, DIM)) for _ in range(2)]
    columns = torch.tensor([4, 8, 16, uneven.DENSE, 4, 8, 16, 4] * 2).expand(LAYERS, -1)
    store = KdaStore(tokens.random(LAYERS, SLOTS, heads, 2 * DIM, 24).to(dtype), heads, DIM, DIM, columns, period, None, weights)
    slots = torch.arange(1, SLOTS, device="cuda", dtype=torch.int32)
    on_values, on_keys = (x.cuda()[:, None] for x in weights)

    def check(exact, what, worse):
        cut, scales = store.expand(everything, slots), on_values[..., None] * on_keys[..., None, :]
        for size in (4, 8, 16):
            some = (columns == size).nonzero(as_tuple=True)
            old, new = ((x * scales).double().transpose(1, 2)[some] for x in (exact, cut))
            sizes = torch.linalg.svdvals(old)
            whole, best = sizes.square().sum(-1).sqrt(), sizes[..., size:].square().sum(-1).sqrt()
            extra = (size_of(new - old) - best) / whole
            print(f"{what}, size {size}: best {(best / whole).mean():.4f}, extra {extra.mean():.5f}, at most {extra.max():.4f}")
            assert extra.mean() < worse * (best / whole).mean() + (0.001 if dtype == torch.float32 else 0.004)

    store.reset(slots)
    states = tokens.random(LAYERS, len(slots), heads, DIM, DIM) * 0.8 ** torch.arange(DIM, device="cuda")
    states = states @ torch.linalg.qr(tokens.random(DIM, DIM))[0]
    store.compress(everything, slots, states)
    check(states, "prompt", 0.1)  # what `adaptive.factor` promises
    for t in range(2 * period):
        exact = store.expand(everything, slots)
        store.before_decode()
        for layer in range(LAYERS):
            raw, meaning = tokens.draw(len(slots))
            store.decode(layer, *raw, slots, torch.empty(len(slots), heads, DIM, dtype=dtype, device="cuda"))
            exact[layer] = kda.dense_step(exact[layer], *meaning)[1]
        store.after_decode(slots)
    check(exact, "fold", 0.02)


IMPORT_PLUGIN = """
import types
from sglang.srt.configs.mamba_utils import KimiLinearCacheParams, KimiLinearStateShape
from lowrank_qwen.sglang_kda import plugin

# two layers of 32 heads on two GPUs
plugin.linear_attn_tp_size, plugin.get_parallel = lambda: 2, lambda: types.SimpleNamespace(pp_size=1)
shape = KimiLinearStateShape.create(tp_world_size=2, num_heads=32, head_dim=128, conv_kernel_size=4)
config = types.SimpleNamespace(linear_layer_ids=[1, 3], num_hidden_layers=4, linear_attn_config={"num_heads": 32})
params = plugin._factored_cache_params(lambda _: KimiLinearCacheParams(shape=shape, layers=[0]), config)
print("a slot:", *params.shape.temporal, params.dtype.temporal)
"""


def write_ranks(path):
    """Costs with which three states on the second GPU stay full size, and none on the first."""
    cost = 1e-3 * torch.rand(2 * 32, DIM + 1, generator=torch.Generator().manual_seed(0)).cumsum(-1).flip(-1)
    cost[torch.tensor([16, 17, 32 + 20])] *= 1e6
    cost[:16], cost[32:48] = 0, 0
    torch.save({"costs": {"output": cost}}, path)


@pytest.mark.parametrize(
    "state, kernels, weighted, expected",
    [
        ("adaptive-u16-int8-w8-r16", "decode,fold", "0", "a slot: 1 136 ROWS torch.bfloat16"),
        ("adaptive-u16-bf16-w8-r16", "", "0", "a slot: 16 256 24 torch.bfloat16"),
        ("adaptive-u16-int8-w8-r16", "", "0", "needs LOWRANK_QWEN_CUDA=decode,fold"),
        ("adaptive-u16-int8-w8-r16", "decode", "0", "needs LOWRANK_QWEN_CUDA=decode,fold"),
        ("adaptive-u16-int8-w4-r16", "decode,fold", "0", "a write-back every 8 tokens"),
        ("adaptive-u16-int8-w8-r16", "decode,fold", "1", "cuts without weights"),
    ],
)
def test_plugin_takes_int8_only_with_the_cuda_kernels(state, kernels, weighted, expected, tmp_path):
    more = dict(LOWRANK_QWEN_ADAPTIVE=state, LOWRANK_QWEN_CUDA=kernels, LOWRANK_QWEN_WEIGHTED=weighted)
    more["LOWRANK_QWEN_RANKS"] = str(tmp_path / "ranks.pt")
    write_ranks(more["LOWRANK_QWEN_RANKS"])
    # 16 heads: 16 rows for each, 12 for its buffer, one more, and 5 more for every full-size state of the fullest GPU.
    from lowrank_qwen import adaptive
    from lowrank_qwen.sglang_kda.store import layout

    config, halves = adaptive.AdaptiveState.parse("adaptive-u16-int8-w8-r16"), (slice(0, 16), slice(16, 32))
    parts = [layout(config, more["LOWRANK_QWEN_RANKS"], False, 2, 32, (slice(0, 2), heads))[0] for heads in halves]
    full = [int((columns == uneven.DENSE).sum()) for columns in parts]
    assert full[0] != full[1]
    expected = expected.replace("ROWS", str(16 * (16 + 12 + 1) + -(-5 * max(full) // 2)))
    done = subprocess.run([sys.executable, "-c", IMPORT_PLUGIN], env=os.environ | more, capture_output=True, text=True)
    assert expected in done.stdout + done.stderr[-2000:], done.stderr[-2000:]
    assert (done.returncode == 0) == expected.startswith("a slot")
