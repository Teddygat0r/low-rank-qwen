"""The write-back of KDA states in int8 (`sglang_adaptive/cuda/fold_kda.cu`) on unusual states. Needs a GPU.

What it loses is compared with `KdaStore.compress`, PyTorch's cut of the exact states into the same format.
"""

import itertools
from pathlib import Path

import pytest
import torch

from lowrank_qwen import adaptive, uneven

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")
pytest.importorskip("lowrank_qwen.sglang_states")

DIM, LAYERS, SLOTS, PERIOD, ALL = 128, 2, 9, 8, (1 << 8) - 1
SIZES = (4, 8, 16, uneven.DENSE)


def make_store(columns, layers, slots, fill=0.0):
    from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW
    from lowrank_qwen.sglang_kda.store import KdaStore

    heads = columns.shape[1]
    rows = KdaStore.rows_of_slot(columns, heads * -(-int(columns.sum()) // (layers * heads)), PERIOD, True)
    pool = torch.full((layers, slots, 1, INT8_ROW, rows), fill, dtype=torch.bfloat16, device="cuda")
    return KdaStore(pool, heads, DIM, DIM, columns, PERIOD, int8=True)


def mixed_sizes(heads):
    sizes = torch.tensor([4, 8, 16, uneven.DENSE, 4, 8, 16, 4] * (heads // 8))
    return torch.stack([sizes, sizes.flip(0)])


def size_of(states):
    return states.double().flatten(-2).norm(dim=-1)


def fill(store, slots, tokens, decay, marks, copy=0):
    """Give the states the buffers `tokens` `[layers, slots, heads, period, 256]` and the products `decay`."""
    for rows, layer in zip(store.buffer_rows, tokens, strict=True):
        store.write_tokens(rows, slots, layer.transpose(0, 1))
    store.decays[:, copy, slots.long()] = decay.float()
    store.decays[:, 1 - copy, slots.long()] = float("nan")  # must not be read
    store.marks[:, slots.long()] = marks | copy << 16


def after_fold(store, slots):
    from lowrank_qwen.sglang_adaptive.cuda.fold import fold

    fold(store, slots)
    store.reset(slots)
    return store.expand(slice(0, len(store.pool)), slots).double()


@pytest.mark.parametrize("heads", [16, 32])
@pytest.mark.parametrize(
    "case",
    [
        "tokens", "no tokens", "half the tokens", "nothing at all", "no state", "one token and no state", "same key",
        "nearly the same key", "same key and no state", "stored keys", "cancelling tokens", "wiped out", "zero writes",
        "zero keys", "huge", "tiny", "fading channels", "fading channels and no state",
    ],
)  # fmt: skip
def test_fold_of_unusual_states(case, heads):
    generator = torch.Generator("cuda").manual_seed(heads)

    def random(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    store = make_store(mixed_sizes(heads), LAYERS, SLOTS, float("nan"))
    slots = torch.tensor([5, 0, 7, 2, 3], dtype=torch.int32, device="cuda")
    batch, everything = (LAYERS, len(slots), heads), slice(0, LAYERS)
    turn = torch.linalg.qr(random(DIM, DIM))[0]
    state = (random(*batch, DIM, DIM) * 0.7 ** torch.arange(DIM, device="cuda")) @ turn
    writes, keys = random(*batch, PERIOD, DIM), random(*batch, PERIOD, DIM)
    log_gates = -0.2 * torch.rand(*batch, PERIOD, DIM, generator=generator, device="cuda")
    marks, factor = ALL, {"huge": 1e12, "tiny": 1e-12}.get(case, 1.0)
    if "no state" in case or case in ("nothing at all", "cancelling tokens"):
        state = 0 * state
    if "same key" in case:
        keys = keys[..., :1, :] + (1e-3 if "nearly" in case else 0) * keys
    if case in ("no tokens", "nothing at all"):
        marks = 0
    elif case == "half the tokens":
        marks = 0b11110000
    elif case == "one token and no state":
        marks = 1
    elif case == "cancelling tokens":
        writes[..., 4:, :], keys[..., 4:, :], log_gates = -writes[..., :4, :], keys[..., :4, :], 0 * log_gates
    elif case == "wiped out":
        log_gates[..., 4, :] = -10
    elif case == "zero writes":
        writes = 0 * writes
    elif "fading" in case:  # neighbours from gates of exp(-10), the least there is, to gates of 1
        log_gates = log_gates * 50 * (torch.arange(DIM, device="cuda") % 3 == 0)
    state, writes = factor * state, factor * writes
    store.compress(everything, slots, state)
    if case == "stored keys":
        keys = random(*batch, PERIOD, DIM) @ store.expand(everything, slots)
    keys = 0 * keys if case == "zero keys" else torch.nn.functional.normalize(keys, dim=-1)
    here = (marks >> torch.arange(PERIOD, device="cuda") & 1).bool()
    products = (log_gates * here[:, None]).double().cumsum(-2).exp()
    rows = torch.cat([writes, (keys / products).float()], dim=-1)
    untouched = store.pool.clone()
    # Anything may be where there is no token.
    fill(store, slots, rows.where(here[:, None], float("nan")), products[..., -1, :], marks, copy=heads // 16 - 1)
    exact = store.expand(everything, slots).double()

    # Rounding errors are relative to what was there before, as far as the gates of the channels left of it.
    channels = products[..., -1, None, :]
    parts = [size_of(exact), size_of(state * channels)]
    parts += [((writes * here[:, None]).norm(dim=-1) * (keys * products[..., -1:, :] / products).norm(dim=-1)).amax(-1)]
    scale = torch.stack(parts).amax(0).clamp_min(1e-30)
    energy = torch.linalg.eigvalsh(exact.mT @ exact).flip(-1).clamp_min(0)  # squares of the singular values
    lost = {"cuda": size_of(after_fold(store, slots) - exact) / scale}
    free = [slot for slot in range(SLOTS) if slot not in slots.tolist()]
    assert torch.equal(store.pool[:, free].view(torch.int16), untouched[:, free].view(torch.int16))
    store.compress(everything, slots, (exact / factor).float())  # which cannot cut huge or tiny states
    lost["pytorch"] = size_of(store.expand(everything, slots).double() * factor - exact) / scale
    for size in SIZES:
        chosen = (store.columns == size).to("cuda")[:, None].expand(batch)
        best = energy[chosen][:, size if size != uneven.DENSE else DIM :].sum(-1).sqrt() / scale[chosen]
        cuda, pytorch = (lost[kind][chosen] - best for kind in ("cuda", "pytorch"))
        print(
            f"size {size}: extra {cuda.mean():.5f}, at most {cuda.max():.4f}, "
            f"with PyTorch {pytorch.mean():.5f}, at most {pytorch.max():.4f}"
        )
        # The kernel multiplies rows in bfloat16, which shows where they cancel and nothing else is left. False for NaN too.
        margin = 0.004 if case == "cancelling tokens" else 0.001
        assert cuda.mean() < 1.2 * pytorch.mean() + margin and cuda.max() < 1.2 * pytorch.max() + 0.01


@pytest.mark.parametrize("size", SIZES)
def test_slow_channels_next_to_fast_ones(size):
    """`key / D` in int8 would lose the channels that remember: the same rows in that format are far off."""
    from lowrank_qwen.sglang_adaptive.delayed import pack_int8, unpack_int8

    generator, slots = torch.Generator("cuda").manual_seed(0), torch.arange(3, 7, device="cuda", dtype=torch.int32)
    store = make_store(torch.full((LAYERS, 16), size), LAYERS, SLOTS)
    shape = (LAYERS, len(slots), 16, PERIOD, DIM)
    writes, keys = (torch.randn(shape, generator=generator, device="cuda") for _ in range(2))
    writes[..., 4:, :] = 0  # rank 4 at most, so that no cut loses anything
    keys = torch.nn.functional.normalize(keys, dim=-1)
    gates = torch.where(torch.arange(DIM, device="cuda") % 4 == 0, -4.0, -0.01).double()  # per token
    products = (gates * torch.arange(1, PERIOD + 1, device="cuda")[:, None]).exp()
    rows = torch.cat([writes, (keys / products).float()], dim=-1)
    exact = writes.double().mT @ (keys * products[-1] / products)
    store.reset(slots)
    store.compress(slice(0, LAYERS), slots, 0 * exact.float())
    fill(store, slots, rows, products[-1].expand(LAYERS, len(slots), 16, DIM), ALL)
    before = (size_of(store.expand(slice(0, LAYERS), slots) - exact) / size_of(exact)).max()
    after = (size_of(after_fold(store, slots) - exact) / size_of(exact)).max()
    coarse = unpack_int8(pack_int8(rows))[..., DIM:].double()
    in_int8 = (size_of(writes.double().mT @ (coarse * products[-1]) - exact) / size_of(exact)).min()
    print(f"lost {before:.4f} in the buffer, {after:.4f} after the fold; with key / D in int8 at least {in_int8:.2f}")
    assert before < 0.02 and after < 0.03 and in_int8 > 0.2


def test_gates_close_to_one_are_not_lost():
    """Rounding to the nearest would undo a decay by less than half a step at every fold, always."""
    store, slots = make_store(mixed_sizes(16), LAYERS, SLOTS), torch.arange(SLOTS, device="cuda", dtype=torch.int32)
    generator, everything, folds = torch.Generator("cuda").manual_seed(0), slice(0, LAYERS), 60
    left, right = (torch.randn(LAYERS, SLOTS, 16, DIM, 4, generator=generator, device="cuda") for _ in range(2))
    store.compress(everything, slots, left @ right.mT)
    before = store.expand(everything, slots).double()
    for _ in range(folds):
        store.marks[:] = 0
        store.decays[:] = 0.999
        states = after_fold(store, slots)
    kept = (states * before).sum((-2, -1)) / (before * before).sum((-2, -1)) / 0.999**folds
    for size in SIZES:
        some = kept[(store.columns == size).to("cuda")[:, None].expand(kept.shape)]
        print(f"size {size}: kept {some.mean():.4f} of what should be left, {some.min():.4f} to {some.max():.4f}")
        assert (some.mean() - 1).abs() < 0.01  # of 0.06 that were to be forgotten


def errors_of_full_states(write_backs, gates, writes, every=1):
    """States of full size over many write-backs with the kernels, in the format they had before (a scale per 32
    numbers) and in bfloat16. Returns by kind how much there is of what should be, per group of channels, and the squared
    error of all."""
    from lowrank_qwen.sglang_adaptive.delayed import pack_int8, unpack_int8

    heads, everything = 8, slice(0, LAYERS)
    store, slots = make_store(torch.full((LAYERS, heads), uneven.DENSE), LAYERS, 4), torch.tensor([2, 0], device="cuda")
    slots, generator = slots.int(), torch.Generator("cuda").manual_seed(0)

    def random(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    batch, log_gates = (LAYERS, len(slots), heads), torch.tensor(gates, device="cuda").double().log()
    decay = (log_gates[torch.arange(DIM, device="cuda") % len(gates)] * PERIOD).exp()
    sizes = 0.5 ** torch.arange(DIM, device="cuda") + 0.02  # a few strong directions, as in the models
    state = random(*batch, DIM, DIM) * sizes @ torch.linalg.qr(random(DIM, DIM))[0]
    store.compress(everything, slots, state)
    common = random(*batch, 1, DIM)
    exact, others = state.double(), {"before": state, "bf16": state}
    for n in range(write_backs):
        rows, marks = torch.zeros(*batch, PERIOD, 2 * DIM, device="cuda"), 0
        if writes and n % every == 0:  # keys have much in common, as in the models
            keys = torch.nn.functional.normalize(random(*batch, PERIOD, DIM) + 4 * common, dim=-1)
            rows, marks = torch.cat([writes * random(*batch, PERIOD, DIM), keys / decay.float()], dim=-1), ALL
        if marks:
            store.write_tokens(store.buffer_rows.flatten(), slots, rows.transpose(1, 2).flatten(0, 1))
        store.decays[:], store.marks[:] = decay.float(), marks
        from lowrank_qwen.sglang_adaptive.cuda.fold import fold

        fold(store, slots)
        store.reset(slots)
        new = rows[..., :DIM].double().mT @ rows[..., DIM:].double()
        exact = (exact + new) * decay
        for kind, x in others.items():
            x = ((x + new) * decay).float()
            if kind == "before":
                others[kind] = unpack_int8(pack_int8(x.unflatten(-2, (-1, 2)).flatten(-2))).view(x.shape)
            else:
                others[kind] = adaptive.round_factors(x, torch.bfloat16)
    others["now"], found = store.expand(everything, slots), {}
    for kind, x in others.items():
        kept = [
            ((x * exact)[..., i :: len(gates)].sum() / exact[..., i :: len(gates)].square().sum()).item()
            for i in range(len(gates))
        ]
        found[kind] = kept, ((x - exact).square().sum() / exact.square().sum()).item()
        print(f"{kind:6s} kept", *(f"{x:.4f}" for x in kept), f"squared error {found[kind][1]:.2e}")
    return found


def test_full_states_are_nearly_as_exact_as_in_bfloat16():
    """What they had before, a scale per 32 numbers and random rounding, must not pass."""
    found = errors_of_full_states(300, (0.9999, 0.999, 0.99, 0.9), writes=0.3)
    now, before, bf16 = (found[kind][1] for kind in ("now", "before", "bf16"))
    limit = 2 * bf16
    assert now < limit < before / 2


@pytest.mark.parametrize("every", [0, 50], ids=["nothing new", "rarely something new"])
def test_channels_fade_over_2500_write_backs(every):
    """In a simulation, rounding to the nearest without a shift kept 1.2 times as much as it should have for the gate
    0.9999, and 27 times for 0.9997."""
    found = errors_of_full_states(2500, (0.9999, 0.9998, 0.9997), writes=0.05 * bool(every), every=max(every, 1))
    assert all(abs(x - 1) < 0.02 for x in found["now"][0]), found["now"]


def test_rows_gigabytes_apart(monkeypatch):
    """A state may sit in another layer than its buffer, with many requests more than 2^31 bytes away."""
    from lowrank_qwen.sglang_adaptive.cuda import first_cut, fold

    slots, everything, folded = torch.tensor([5, 0, 7], dtype=torch.int32, device="cuda"), slice(0, LAYERS), []
    for slots_in_pool in (SLOTS, 24_000):
        generator = torch.Generator("cuda").manual_seed(0)  # the same states, and the same rounding of both kinds
        adaptive.rounding_generator.cache_clear()
        for kernels in first_cut, fold:
            monkeypatch.setattr(kernels, "_seeds", itertools.count(1))
        store = make_store(mixed_sizes(16), LAYERS, slots_in_pool)
        states = torch.randn(LAYERS, len(slots), 16, DIM, DIM, generator=generator, device="cuda")
        store.compress(everything, slots, states * 0.7 ** torch.arange(DIM, device="cuda"))
        rows = torch.randn(LAYERS, len(slots), 16, PERIOD, 2 * DIM, generator=generator, device="cuda")
        fill(store, slots, rows, torch.ones(LAYERS, len(slots), 16, DIM, device="cuda"), ALL)
        folded.append(after_fold(store, slots))
        distance = int((store.buffer_rows - store.first_rows).abs().max()) * store.row * 2
        del store
    assert distance > 2**31 and folded[0].isfinite().all()
    assert torch.equal(*folded)


@pytest.mark.parametrize("case", ["rank 8, a", "rank 8, b", "rank 16"])
def test_nearly_dependent_keys(case):
    """The states of the test of the same name in `test_cuda_fold.py`, in other orders and with other signs."""
    saved = torch.load(Path(__file__).parent / "data" / "nearly_dependent_keys.pt")[case]
    rank, heads, layers, count = len(saved["rows"]) - PERIOD, 32, 2, 18
    batch, slots = (layers, count, heads), torch.arange(count, dtype=torch.int32, device="cuda")
    generator, halves = torch.Generator("cuda").manual_seed(0), []
    for half in saved["rows"].cuda().float().split(DIM, dim=-1):
        order = torch.rand(*batch, 1, DIM, generator=generator, device="cuda").argsort(-1)
        signs = torch.randint(0, 2, (*batch, 1, DIM), generator=generator, device="cuda") * 2 - 1
        halves.append(half.expand(*batch, -1, -1).gather(-1, order.expand(*batch, len(half), DIM)) * signs)
    rows = torch.cat(halves, dim=-1)
    store = make_store(torch.full((layers, heads), rank), layers, count)
    store.compress(slice(0, layers), slots, rows[..., :rank, :DIM].mT @ rows[..., :rank, DIM:])
    products = saved["totals"][-PERIOD:].cuda().double().exp()[:, None]  # one gate for all channels of a head
    tokens = torch.cat([rows[..., rank:, :DIM], (rows[..., rank:, DIM:] / products).float()], dim=-1)
    fill(store, slots, tokens, products[-1].expand(*batch, DIM), ALL)
    exact = store.expand(slice(0, layers), slots).double()
    lost = size_of(after_fold(store, slots) - exact) / size_of(exact)
    print(f"{case}: lost {lost.mean():.5f} of the state, at most {lost.max():.5f}")
    assert lost.max() < 0.02  # false for NaN too
