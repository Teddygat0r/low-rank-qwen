"""Folds in plain CUDA (`sglang_adaptive.cuda.fold`) of unusual states, and what Triton's lose there. Needs a GPU.

`LOWRANK_QWEN_CUDA=fold pytest tests/test_delayed.py -k rebasis` tests the same kernels on states like real ones.
"""

import itertools

import pytest
import torch

from lowrank_qwen import uneven

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")
pytest.importorskip("lowrank_qwen.sglang_states")

DIM, LAYERS, SLOTS = 128, 2, 9
SIZES = (4, 8, uneven.DENSE)


@pytest.mark.parametrize("period", [4, 8])
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
@pytest.mark.parametrize("HEADS", [32, 48])  # of Qwen3.5-4B and 9B, and of the 27B
@pytest.mark.parametrize(
    "case",
    [
        "tokens", "no tokens", "half the tokens", "nothing at all", "no state", "one token and no state", "same key",
        "nearly the same key", "same key and no state", "stored keys", "cancelling tokens", "wiped out", "zero writes",
        "zero keys", "huge", "tiny",
    ],
)  # fmt: skip
def test_fold_of_unusual_states(case, HEADS, int8, period):
    from lowrank_qwen.sglang_adaptive.cuda.fold import fold
    from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW, DelayedStore, pack_int8

    generator = torch.Generator("cuda").manual_seed(period)

    def random(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    sizes = torch.tensor([4, 8, 8, uneven.DENSE, 4, 8, 4, 4] * (HEADS // 8))
    shape = (INT8_ROW, 16 + period + 1) if int8 else (2 * DIM, 16 + period)
    pool = torch.full((LAYERS, SLOTS, HEADS, *shape), float("nan"), dtype=torch.bfloat16, device="cuda")
    store = DelayedStore(pool, 16, DIM, DIM, torch.stack([sizes, sizes.flip(0)]), period, "rebasis", int8)
    slots = torch.tensor([5, 0, 7, 2, 3], dtype=torch.int32, device="cuda")
    batch, everything = (LAYERS, len(slots), HEADS), slice(0, LAYERS)

    turn = torch.linalg.qr(random(DIM, DIM))[0]
    state = (random(*batch, DIM, DIM) * 0.7 ** torch.arange(DIM, device="cuda")) @ turn
    writes, keys = random(*batch, period, DIM), random(*batch, period, DIM)
    log_decays = -0.1 * torch.rand(*batch, period, generator=generator, device="cuda")
    here = torch.ones(period, dtype=torch.bool, device="cuda")
    if "no state" in case or case in ("nothing at all", "cancelling tokens"):
        state = 0 * state
    if "same key" in case:
        keys = keys[..., :1, :] + (1e-3 if "nearly" in case else 0) * keys
    if case in ("no tokens", "nothing at all"):
        here[:] = False
    elif case == "half the tokens":
        here[: period // 2] = False
    elif case == "one token and no state":
        here[1:] = False
    elif case == "cancelling tokens":
        half = period // 2
        writes[..., half:, :], keys[..., half:, :] = -writes[..., :half, :], keys[..., :half, :]
        log_decays = 0 * log_decays
    elif case == "wiped out":
        log_decays[..., period // 2] = -100
    elif case == "zero writes":
        writes = 0 * writes
    elif case in ("huge", "tiny"):
        factor = 1e12 if case == "huge" else 1e-12
        state, writes = factor * state, factor * writes
    store.compress(everything, slots, state)
    if case == "stored keys":
        keys = random(*batch, period, DIM) @ store.expand(everything, slots)
    keys = 0 * keys if case == "zero keys" else torch.nn.functional.normalize(keys, dim=-1)

    rows = store.pool.view(-1, store.row)
    tokens = torch.cat([writes, keys], dim=-1)
    tokens = pack_int8(tokens) if int8 else tokens.bfloat16()
    index = [store._rows(first_rows, period, slots) for first_rows in store.buffer_rows]  # [heads, requests, period]
    for layer in range(LAYERS):
        rows[index[layer]] = tokens[layer].transpose(0, 1)
    totals = (log_decays * here).cumsum(-1).masked_fill(~here, float("inf"))
    store.totals[:, slots.long()] = totals.float()
    exact = store.expand(everything, slots).double()
    before = pool.clone()

    def size_of(states):
        return states.double().flatten(-2).norm(dim=-1)

    # The buffer may hold rows that cancel or are forgotten. Rounding errors are relative to them.
    scale = torch.stack([size_of(exact), size_of(state), size_of(writes * here[:, None])]).amax(0).clamp_min(1e-30)
    energy = torch.linalg.eigvalsh(exact.mT @ exact).flip(-1).clamp_min(0)  # squares of the singular values
    free = [slot for slot in range(SLOTS) if slot not in slots.tolist()]
    extra = {}  # what a fold loses beyond the best cut
    for kind in ("cuda", "triton"):
        pool.copy_(before)
        for layer in range(LAYERS):  # anything may be where there is no token, but Triton's dense kernel needs numbers
            rows[index[layer][..., ~here]] = float("nan") if kind == "cuda" else 0.0
        store.totals[:, slots.long()] = totals.float()
        if kind == "cuda":
            fold(store, slots)
        else:
            for group in store.fold_groups:
                store.fold_group(group, slots)
        assert (pool.view(torch.int16)[:, free] == before.view(torch.int16)[:, free]).all()
        store.reset(slots)
        lost = size_of(store.expand(everything, slots).double() - exact) / scale
        for size in SIZES:
            chosen = (store.columns == size).to("cuda")[:, None].expand(batch)
            best = energy[chosen][:, size if size != uneven.DENSE else DIM :].sum(-1).sqrt() / scale[chosen]
            extra[kind, size] = lost[chosen] - best
    for size in SIZES:
        cuda, triton = extra["cuda", size], extra["triton", size]
        print(
            f"size {size}: extra {cuda.mean():.5f}, at most {cuda.max():.4f}, "
            f"with Triton {triton.mean():.5f}, at most {triton.max():.4f}"
        )
        # The margins are 0.1% of the largest state on average and 1% at most. False for NaN too.
        assert cuda.mean() < 1.2 * triton.mean() + 0.001 and cuda.max() < 1.2 * triton.max() + 0.01


@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
@pytest.mark.parametrize("HEADS, LAYERS, many", [(32, 2, 11_000), (48, 48, 513)], ids=["two layers", "27B"])
def test_rows_gigabytes_apart(HEADS, LAYERS, many, int8, monkeypatch):
    """A state may sit in another layer than its buffer, with many requests more than 2^31 bytes away."""
    from lowrank_qwen.sglang_adaptive.cuda import fold
    from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW, DelayedStore, pack_int8

    sizes, period = torch.tensor([4, 8, 8, uneven.DENSE, 4, 8, 4, 4] * (HEADS // 8)), 8
    shape = (INT8_ROW, 16 + period + 1) if int8 else (2 * DIM, 16 + period)
    slots, everything, folded = torch.tensor([5, 0, 7], dtype=torch.int32, device="cuda"), slice(0, LAYERS), []
    for slots_in_pool in (SLOTS, many):
        torch.manual_seed(0)  # the same states, and the same rounding of both kinds
        monkeypatch.setattr(fold, "_seeds", itertools.count(1))
        pool = torch.zeros(LAYERS, slots_in_pool, HEADS, *shape, dtype=torch.bfloat16, device="cuda")
        columns = torch.stack([sizes, sizes.flip(0)] * (LAYERS // 2))
        store = DelayedStore(pool, 16, DIM, DIM, columns, period, "rebasis", int8)
        state = torch.randn(LAYERS, len(slots), HEADS, DIM, DIM, device="cuda")
        store.compress(everything, slots, state * 0.7 ** torch.arange(DIM, device="cuda"))
        tokens = torch.randn(LAYERS, HEADS, len(slots), period, 2 * DIM, device="cuda")
        for first_rows, layer in zip(store.buffer_rows, tokens, strict=True):
            index = store._rows(first_rows, period, slots)
            store.pool.view(-1, store.row)[index] = pack_int8(layer) if int8 else layer.bfloat16()
        store.totals[:, slots.long()] = 0.0
        fold.fold(store, slots)
        store.reset(slots)
        folded.append(store.expand(everything, slots))
        distance = int((store.buffer_rows - store.first_rows).abs().max()) * store.row * 2
        del pool, store
    assert distance > 2**31 and folded[0].isfinite().all()
    assert torch.equal(*folded)
