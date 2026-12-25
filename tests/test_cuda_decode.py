"""The plain CUDA kernel that reads the states (`cuda/decode.cu`) against the Triton one, on the same states. Needs a GPU."""

import copy

import pytest
import torch
import torch.nn.functional as F

from lowrank_qwen import uneven

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels need a GPU")
pytest.importorskip("lowrank_qwen.sglang_states")

KEY_HEADS, DIM, USED = 16, 128, 65
SHAPES = {  # heads, layers and slots of the pool
    "4B": (32, 3, 70),
    "27B": (48, 3, 70),
    "27B, all layers": (48, 48, 257),
}


def twin(store):
    """A store with the same content and its own memory."""
    other = copy.copy(store)
    other.pool, other.totals = store.pool.clone(), store.totals.clone()
    return other


@pytest.mark.parametrize("period", [4, 8])
@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])  # SGLang has it in the model's format
@pytest.mark.parametrize("shape", SHAPES)
def test_same_as_triton(shape, int8, period, bias_dtype):
    from lowrank_qwen.sglang_adaptive.cuda.decode import decode
    from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW, DelayedStore

    HEADS, LAYERS, SLOTS = SHAPES[shape]
    generator = torch.Generator("cuda").manual_seed(period)

    def random(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    # A mixed layer, one without full-size states, and one with little else. Rank 16 goes to the Triton kernel.
    mixed_sizes = [4, 8, uneven.DENSE, 8 if int8 else 16, 8, 4, 4, 4]
    many = HEADS // 4 - 1
    kinds = [mixed_sizes * (HEADS // 8), [4, 8] * (HEADS // 2), [uneven.DENSE] * many + [4] * (HEADS - many)]
    columns = torch.tensor(kinds * (LAYERS // 3))
    # A multiple of 4 leaves a layer room for whole full-size states.
    rows = -(-int(columns.sum()) // (LAYERS * HEADS) // 4) * 4 + period
    shape = (INT8_ROW, rows + 1) if int8 else (2 * DIM, rows)
    pool = torch.zeros(LAYERS, SLOTS, HEADS, *shape, device="cuda", dtype=torch.bfloat16)
    store = DelayedStore(pool, KEY_HEADS, DIM, DIM, columns, period, int8=int8)
    slots = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(0))[:USED].to("cuda", torch.int32)
    batch = torch.cat([slots[:9], slots.new_tensor([-1, -1]), slots[9:], slots.new_tensor([-1])])
    everything, n = slice(0, LAYERS), len(batch)
    # Columns of very different sizes, and states of very different sizes.
    prompt = random(LAYERS, len(slots), HEADS, DIM, DIM) * 0.9 ** torch.arange(DIM, device="cuda")
    store.compress(everything, slots, prompt * 10 ** random(LAYERS, len(slots), HEADS, 1, 1))
    A_log, dt_bias = torch.linspace(-8, 3, HEADS, device="cuda"), random(HEADS).to(bias_dtype)

    for _ in range(2 * period):
        store.before_decode()
        other = twin(store)
        size = torch.zeros(LAYERS, n, HEADS, device="cuda")
        size[:, batch >= 0] = store.expand(everything, slots).flatten(-2).norm(dim=-1)
        for layer in range(LAYERS):
            mixed = random(n, (2 * KEY_HEADS + HEADS) * DIM).bfloat16()
            a, b = (2 * random(n, HEADS)).bfloat16(), (4 * random(n, HEADS)).bfloat16()
            inputs = (mixed, a, b, A_log, dt_bias, batch)
            expected = torch.full((n, HEADS, DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
            out = expected.clone()
            store.append(layer, store.append_groups[layer], *inputs, expected)
            decode(other, layer, *inputs, out)
            assert (out[batch < 0] == 0).all()
            off = (out.float() - expected.float()).norm(dim=-1)
            # Half the last digit of bfloat16 is 4e-3 of a number. The rest matters where a query hardly reads anything:
            # in some of the 2 million results of all layers it happens to be at right angles to the state or the key.
            # In int8 it has 16 bits.
            decay = (-A_log.exp() * F.softplus(a.float() + dt_bias.float())).exp()
            write = mixed[:, 2 * KEY_HEADS * DIM :].view(n, HEADS, DIM).float().norm(dim=-1) + decay * size[layer]
            allowed = 5e-3 * expected.float().norm(dim=-1) + DIM**-0.5 * (1e-5 * decay * size[layer] + 1e-7 * write)
            assert (off <= allowed).all(), (off / allowed.clamp_min(1e-30)).max()
        # Both take fast logarithms, which are off by 1e-7 or so times the speed of forgetting, up to 20 here.
        assert torch.allclose(other.totals, store.totals, rtol=1e-5, atol=1e-5)
        # The new rows. The random part of int8's rounding depends on the last bit of a number, so it may
        # differ, but by no more than one step (two where the scale is rounded the other way), and right on average.
        rows = store.buffer_rows[:, None] + store.slot_rows * slots[:, None].long() + store.steps % period
        written, copied, kept = store._read(rows), other._read(rows), store.pool.view(-1, store.row)[rows]
        for half in (slice(0, DIM), slice(DIM, None)):
            off = (copied - written)[..., half] / written[..., half].abs().amax(-1, keepdim=True)
            assert off.abs().max() <= (2 / 126 if int8 else 1 / 128)
            assert off.mean().abs() < 5e-5
        # Nothing else was touched.
        for x in (store, other):
            x.pool.view(-1, x.row).view(torch.int16)[rows] = 0
        assert torch.equal(other.pool.view(torch.int16), store.pool.view(torch.int16))
        store.pool.view(-1, store.row)[rows] = kept
        store.after_decode(slots)
