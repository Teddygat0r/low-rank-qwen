"""The weighted cut and the int8 rounding that scripts/drift_where.py puts around the kernels, on the CPU."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import cut_lab  # noqa: E402
import drift_where  # noqa: E402

from lowrank_qwen import adaptive, uneven  # noqa: E402
from lowrank_qwen.sglang_adaptive.delayed import DelayedStore, pack_int8, unpack_int8  # noqa: E402

COLUMNS, REQUESTS, PERIOD, ALL = torch.tensor([[4, 8, 16, uneven.DENSE]]), 3, 8, slice(0, 1)


def make_store() -> DelayedStore:
    """A store in fp32 whose fold is a plain truncated SVD, since the kernels need a GPU."""
    heads = COLUMNS.shape[1]
    stored = -(-int(COLUMNS.sum()) // uneven.DENSE) * uneven.DENSE
    pool = torch.zeros(1, REQUESTS, (stored + heads * PERIOD) * 256)
    store = DelayedStore(pool, heads, 128, 128, COLUMNS, PERIOD)

    def fold(slots):
        states = store.expand(ALL, slots)[0]  # [requests, heads, 128, 128]
        rows = store.pool.view(-1, store.row)
        for head, size in enumerate(COLUMNS[0].tolist()):
            index = store._rows(store.first_rows[0, head : head + 1], size, slots)[0]
            if size == uneven.DENSE:
                rows[index] = states[:, head].reshape(REQUESTS, size, 256)
            else:
                u, s, v = torch.linalg.svd(states[:, head].double())
                left, right = u[..., :size] * s[:, None, :size], v.mT[..., :size]
                rows[index] = torch.cat([left, right], dim=-2).mT.float()
        store.reset(slots)

    store.fold = fold
    return store


def write_tokens(store: DelayedStore, slots: torch.Tensor) -> torch.Tensor:
    """`PERIOD` tokens, without any decay. Returns the exact states `[requests, heads, 128, 128]`."""
    exact, heads = store.expand(ALL, slots)[0], COLUMNS.shape[1]
    for token in range(PERIOD):
        new = torch.randn(REQUESTS, heads, 256) * torch.linspace(0.2, 3, 256)
        buffers = store.pool.view(REQUESTS, -1, 256)[:, -heads * PERIOD :]
        buffers[:, token::PERIOD] = new
        store.totals[0, :, :, token] = 0
        exact = exact + new[..., :128, None] * new[..., None, 128:]
        store.before_decode()
        store.after_decode(slots)
    return exact


@pytest.mark.parametrize("int8", [None, "int8", "int8scaled"])
def test_a_scaled_fold_is_the_best_weighted_cut(int8):
    torch.manual_seed(0)
    weights = torch.rand(COLUMNS.shape[1], 256) + 0.3
    store, slots = make_store(), torch.arange(REQUESTS)
    drift_where.change_store(store, weights, int8)
    for _ in range(3):
        exact = write_tokens(store, slots)
        found = store.expand(ALL, slots)[0]
        for head, size in enumerate(COLUMNS[0].tolist()):
            wanted = exact[:, head]
            if size != uneven.DENSE:
                u, s, v = torch.linalg.svd(wanted.double())
                on_values, on_keys = (torch.diag(x).square().expand(REQUESTS, -1, -1) for x in weights[head].split(128))
                left, right = cut_lab.cut(u * s[:, None], v.mT, size, on_values, on_keys)
                wanted = left @ right.mT
            off = (found[:, head] - wanted).norm() / wanted.norm()
            assert off < (0.03 if int8 else 1e-4), (size, off)
            assert not int8 or off > 1e-4  # it did round


def test_round_int8_is_what_the_pool_does():
    x = torch.randn(7, 3, 256) * torch.logspace(-3, 2, 7)[:, None, None]
    x[2, 1] = 0
    torch.manual_seed(0)
    found = drift_where.round_int8(x)
    adaptive.rounding_generator.cache_clear()  # the pool's own random numbers, which start at seed 0 too
    torch.testing.assert_close(found, unpack_int8(pack_int8(x)), atol=0, rtol=0)


def test_strongest_first():
    torch.manual_seed(0)
    rows = torch.randn(5, 8, 256)
    rows[..., 128:] = torch.linalg.qr(rows[..., 128:].mT)[0].mT
    rows[..., 3, :128] *= 30
    turned = drift_where.strongest_first(rows)
    state = [x[..., :128].mT @ x[..., 128:] for x in (rows, turned)]
    torch.testing.assert_close(state[0], state[1], atol=1e-3, rtol=1e-3)
    right = turned[..., 128:]
    torch.testing.assert_close(right @ right.mT, torch.eye(8).expand(5, 8, 8), atol=1e-5, rtol=0)
    energy = turned[..., :128].norm(dim=-1)
    strongest = torch.linalg.matrix_norm(rows[..., :128], ord=2)
    torch.testing.assert_close(energy[:, 0], strongest, rtol=1e-3, atol=0)


def test_costs_can_count_every_text_the_same():
    a, b = torch.rand(100, 6), torch.rand(100, 6)
    runs = {(text, "energy", r): {"cost": x / r} for text, x in (("a", a), ("b", 1000 * b)) for r in (4, 8, 16)}
    plain = drift_where.costs_from_lab({"runs": runs}, "energy")
    even = drift_where.costs_from_lab({"runs": runs}, "energy:even")
    a, b = a[64:].mean(0), b[64:].mean(0)
    torch.testing.assert_close(plain[:, 4], (a + 1000 * b) / 8)
    torch.testing.assert_close(even[:, 16], (a / a.sum() + b / b.sum()) / 4)
