"""The plain CUDA kernel that reads the states (`cuda/decode.cu`) against the Triton one and against float64, on the same
states. Needs a GPU."""

import copy
import math

import pytest
import torch

from lowrank_qwen import uneven

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels need a GPU")
pytest.importorskip("lowrank_qwen.sglang_states")

KEY_HEADS, DIM, USED = 16, 128, 66
SHAPES = {  # heads, layers and slots of the pool
    "4B": (32, 4, 71),
    "27B": (48, 4, 71),
    "27B, all layers": (48, 48, 257),
}


def twin(store):
    """A store with the same content and its own memory."""
    other = copy.copy(store)
    other.pool, other.totals = store.pool.clone(), store.totals.clone()
    return other


def exact_output(states, mixed, a, b, A_log, dt_bias):
    """What a token `[requests, ...]` should give on dense `states` in float64: the output, what its errors are relative
    to, and the logarithm of the decay."""
    heads = len(A_log)
    mixed, a, b, A_log, dt_bias = (x.double() for x in (mixed, a, b, A_log, dt_bias))
    queries, keys, values = mixed.split([KEY_HEADS * DIM, KEY_HEADS * DIM, heads * DIM], dim=-1)
    query, key = (
        x.view(-1, KEY_HEADS, 1, DIM).expand(-1, -1, heads // KEY_HEADS, -1).flatten(1, 2) for x in (queries, keys)
    )
    query, key = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (query, key))
    query = query * DIM**-0.5
    log_decay = -A_log.exp() * torch.nn.functional.softplus(a + dt_bias)
    decay = log_decay.exp()[..., None]
    at_query, at_key = (decay * (states.double() @ x[..., None])[..., 0] for x in (query, key))
    added = b.sigmoid()[..., None] * (values.view(-1, heads, DIM) - at_key) * (query * key).sum(-1, keepdim=True)
    # The two parts of the output may cancel. And a query may miss the state almost completely, which 16 bits of it
    # (int8) cannot tell to better than 1e-5 of the state's size.
    size = at_query.norm(dim=-1) + added.norm(dim=-1)
    scale = size + 5e-3 * DIM**-0.5 * states.double().flatten(-2).norm(dim=-1)
    return at_query + added, scale, log_decay


def make_store(shape, int8, period, random):
    """A store with a prompt in some of its slots, those slots, and a batch of them with padding."""
    from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW, DelayedStore

    HEADS, LAYERS, SLOTS = SHAPES[shape]
    # A mixed layer, one without full-size states and rank 16, one with little but full-size states and one with little
    # but rank 16. The number of requests is odd, so that the last group of the kernel is not full. Rank 32 goes to Triton.
    mixed_sizes = [4, 8, uneven.DENSE, 16, 8, 4, 4, 16]
    full = HEADS // 4 - 1
    kinds = [
        mixed_sizes * (HEADS // 8),
        [4] * (HEADS // 2) + [8] * (HEADS // 2),
        [uneven.DENSE] * full + [4] * (HEADS - full),
        [16] * (HEADS - 3) + [8] * 2 + [4 if int8 else 32],
    ]
    columns = torch.tensor(kinds * (LAYERS // len(kinds)))
    whole = uneven.DENSE // math.gcd(uneven.DENSE, HEADS)  # so that a layer has room for whole full-size states
    rows = -(-int(columns.sum()) // (LAYERS * HEADS) // whole) * whole + period
    shape = (INT8_ROW, rows + 1) if int8 else (2 * DIM, rows)
    pool = torch.zeros(LAYERS, SLOTS, HEADS, *shape, device="cuda", dtype=torch.bfloat16)
    store = DelayedStore(pool, KEY_HEADS, DIM, DIM, columns, period, int8=int8)
    slots = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(0))[:USED].to("cuda", torch.int32)
    batch = torch.cat([slots[:9], slots.new_tensor([-1, -1]), slots[9:], slots.new_tensor([-1])])
    # Columns of very different sizes, and states of very different sizes.
    prompt = random(LAYERS, len(slots), HEADS, DIM, DIM) * 0.9 ** torch.arange(DIM, device="cuda")
    store.compress(slice(0, LAYERS), slots, prompt * 10 ** random(LAYERS, len(slots), HEADS, 1, 1))
    return store, slots, batch


@pytest.mark.parametrize("period", [4, 8])
@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])  # SGLang has it in the model's format
@pytest.mark.parametrize("shape", SHAPES)
def test_same_as_triton(shape, int8, period, bias_dtype):
    from lowrank_qwen.sglang_adaptive.cuda.decode import decode

    HEADS, LAYERS, _ = SHAPES[shape]
    generator = torch.Generator("cuda").manual_seed(period)

    def random(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    store, slots, batch = make_store(shape, int8, period, random)
    everything, n, columns = slice(0, LAYERS), len(batch), store.columns
    A_log, dt_bias = torch.linspace(-8, 3, HEADS, device="cuda"), random(HEADS).to(bias_dtype)

    worst = {}  # largest errors of this kernel and of Triton's, by size
    worst_total = 0.0
    for _ in range(2 * period):
        store.before_decode()
        other = twin(store)
        states, log_decays = store.expand(everything, slots), []
        for layer in range(LAYERS):
            mixed = random(n, (2 * KEY_HEADS + HEADS) * DIM).bfloat16()
            a, b = (2 * random(n, HEADS)).bfloat16(), (4 * random(n, HEADS)).bfloat16()
            inputs = (mixed, a, b, A_log, dt_bias, batch)
            expected = torch.full((n, HEADS, DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
            out = expected.clone()
            store.append(layer, store.append_groups[layer], *inputs, expected)
            decode(other, layer, *inputs, out)
            assert (out[batch < 0] == 0).all()
            here = batch >= 0
            exact, scale, log_decay = exact_output(states[layer], mixed[here], a[here], b[here], A_log, dt_bias)
            log_decays.append(log_decay)
            # Half the last digit of bfloat16 is at most 4e-3 of a number, and on average over a row less.
            for size in columns[layer].unique().tolist():
                chosen = (columns[layer] == size).to("cuda")
                off, off_triton = (
                    ((x[here].double() - exact).norm(dim=-1) / scale.clamp_min(1e-30))[:, chosen] for x in (out, expected)
                )
                worst[size] = tuple(map(max, worst.get(size, (0, 0)), (off.max().item(), off_triton.max().item())))
                assert off.max() < 3e-3, (layer, size, off.max(), off_triton.max())
        # The sums of all logarithms so far. The kernel's exponential and logarithm round at the last bit of numbers around
        # 1, and the speed of forgetting, up to 20 here, multiplies that. Without this third part, up to 55 of the 2.4
        # million sums of all 48 layers are over the limit; the worst needs 0.6 of the 2^-23 allowed.
        position = store.steps % period
        new = (slice(None), slots.long(), slice(None), position)
        exact_totals = torch.stack(log_decays).clamp_min(math.log(1e-30))
        if position:
            exact_totals += store.totals[:, slots.long(), :, :position].double().amin(-1)
        allowed = 1e-6 + 1e-5 * exact_totals.abs()
        off = (other.totals[new].double() - exact_totals).abs() - allowed
        worst_total = max(worst_total, (off / A_log.double().exp()).max().item())
        assert worst_total < 2**-23
        other.totals[new] = store.totals[new]
        assert torch.equal(other.totals, store.totals)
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
    print(", ".join(f"size {size}: {ours:.5f}, Triton {theirs:.5f}" for size, (ours, theirs) in worst.items()), end="; ")
    print(f"totals {worst_total * 2**23:.2f} last bits")
