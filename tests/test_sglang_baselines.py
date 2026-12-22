"""The kernels of the published methods must match their equations in plain PyTorch. Needs a GPU."""

import dataclasses

import pytest
import torch

from lowrank_qwen.spectra import Spectra, calibrated_ranks, relative_ranks

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")

LAYERS, SLOTS, KEY_HEADS, HEADS, DIM = 3, 9, 16, 32, 128
LIVE = (3, 5, 8)  # slots of the running requests


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def low_rank_states(rank: int, seed: int, decades: float = 3) -> torch.Tensor:
    """States `[layers, requests, heads, value, key]` with `rank` directions, falling off by `decades` powers of ten."""
    generator = torch.Generator().manual_seed(seed)
    shape = (LAYERS, len(LIVE), HEADS, DIM, rank)
    left, right = (torch.linalg.qr(torch.randn(shape, generator=generator).cuda())[0] for _ in range(2))
    return (left * torch.logspace(0, -decades, rank).cuda()) @ right.mT


@dataclasses.dataclass
class Layer:
    """Gate parameters of one layer and random inputs shaped like a decode step's."""

    generator: torch.Generator

    def __post_init__(self):
        self.A_log = (-3 + 0.3 * torch.randn(HEADS, generator=self.generator)).cuda()
        self.dt_bias = torch.randn(HEADS, generator=self.generator).cuda()
        self.directions = torch.randn(6, (2 * KEY_HEADS + HEADS) * DIM, generator=self.generator)

    def token(self, requests: int):
        """Queries, keys and values that mostly live in a few directions, like the model's."""

        def random(*shape):
            return torch.randn(*shape, generator=self.generator)

        mixed = random(requests, 6) @ self.directions + 0.05 * random(requests, self.directions.shape[1])
        gates = (random(requests, HEADS).cuda().bfloat16() for _ in range(2))
        return mixed.cuda().bfloat16(), *gates, self.A_log, self.dt_bias


def make_store(name: str, pool: torch.Tensor):
    if name == "leapquant":
        pytest.importorskip("leapquant", reason="needs the environment of scripts/setup_leapquant.sh")
        from lowrank_qwen.sglang_baselines.leapquant_store import LeapQuantStore

        return LeapQuantStore(pool, KEY_HEADS)

    from lowrank_qwen.sglang_baselines.buffered import FastRebaseStore, SinkStateStore

    if name == "sinkstate":
        return SinkStateStore(pool, KEY_HEADS, epsilon=1e-3)
    ranks = torch.tensor([8, 13, 16, 30, 32, 50, 64, 0]).repeat(LAYERS, HEADS // 8)  # every kernel size, and dense
    return FastRebaseStore(pool, KEY_HEADS, ranks)


def run_decode(stores, layers, slots, steps):
    """Feed all stores the same tokens; yields their outputs `[stores, layers, requests, heads, value]` per step."""
    for _ in range(steps):
        inputs = [layer.token(len(slots)) for layer in layers]
        outputs = []
        for store in stores:
            store.before_decode()
            out = torch.empty(LAYERS, len(slots), HEADS, DIM, dtype=torch.bfloat16, device="cuda")
            for index, values in enumerate(inputs):
                store.decode(index, *values, slots, out[index])
            store.after_decode(slots[slots >= 0])
            outputs.append(out)
        yield outputs


@needs_gpu
@pytest.mark.parametrize("name", ["sinkstate", "fastrebase", "leapquant"])
def test_decoding_follows_the_dense_state(name):
    from lowrank_qwen.sglang_states import DenseStore

    generator = torch.Generator().manual_seed(1)
    layers = [Layer(generator) for _ in range(LAYERS)]
    dense, store = (
        make(torch.zeros(LAYERS, SLOTS, HEADS, DIM, DIM, device="cuda"))
        for make in (lambda pool: DenseStore(pool, KEY_HEADS), lambda pool: make_store(name, pool))
    )
    start = low_rank_states(rank=6, seed=2, decades=1)
    # Two requests decode for a while; the third joins in the middle of a period, in a used slot.
    first, late = torch.tensor(LIVE[:2], device="cuda"), torch.tensor(LIVE[2:], device="cuda")
    for each in (dense, store):
        each.reset(first)
        each.compress(slice(0, LAYERS), first, start[:, :2].clone())
    assert relative_error(store.expand(slice(0, LAYERS), first), start[:, :2]) < 0.02
    for each in (dense, store):  # `expand` may leave a dense copy behind (LeapQuant), so store again
        each.compress(slice(0, LAYERS), first, start[:, :2].clone())

    slots = torch.tensor([LIVE[0], -1, LIVE[1]], device="cuda", dtype=torch.int32)  # -1: a padding request
    for expected, actual in run_decode([dense, store], layers, slots, steps=21):
        assert relative_error(actual, expected) < 0.05
        assert actual[:, 1].abs().max() == 0
    for each in (dense, store):
        each.pool[:, late] = 0  # what SGLang does when it hands out a slot
        each.reset(late)
        each.compress(slice(0, LAYERS), late, start[:, 2:].clone())
    slots = torch.tensor(LIVE, device="cuda", dtype=torch.int32)
    for expected, actual in run_decode([dense, store], layers, slots, steps=45):
        assert relative_error(actual, expected) < 0.05
    states = slice(0, LAYERS), slots.long()
    assert relative_error(store.expand(*states), dense.expand(*states)) < 0.05


@needs_gpu
@pytest.mark.parametrize("name, period", [("sinkstate", 8), ("fastrebase", 16)])
def test_buffered_tokens_are_exact_until_the_first_clean_up(name, period):
    from lowrank_qwen.sglang_states import DenseStore

    generator = torch.Generator().manual_seed(3)
    layers = [Layer(generator) for _ in range(LAYERS)]
    slots = torch.tensor(LIVE, device="cuda", dtype=torch.int32)
    dense = DenseStore(torch.zeros(LAYERS, SLOTS, HEADS, DIM, DIM, device="cuda"), KEY_HEADS)
    store = make_store(name, torch.zeros(LAYERS, SLOTS, HEADS, DIM, DIM, device="cuda"))
    for each in (dense, store):  # rank 6 fits every head's rank
        each.compress(slice(0, LAYERS), slots.long(), low_rank_states(rank=6, seed=4, decades=1))
    store.clean_up = lambda layers, slots: pytest.fail("cleaned up too early")
    for expected, actual in run_decode([dense, store], layers, slots, steps=period - LAYERS):
        assert relative_error(actual, expected) < 0.01  # outputs are bfloat16


def rebase_reference(W, U, V_old, K_old, loading=1e-4):
    """FastRebase, Algorithm 1, for one head; all matrices hold directions as columns, as in the paper."""
    P = W.mT @ V_old
    Q, R = torch.linalg.qr(V_old - W @ P)
    M_parallel, M_orthogonal = U + K_old @ P.mT, K_old @ R.mT
    A = M_parallel.mT @ M_parallel
    eye = torch.eye(len(A), dtype=A.dtype, device=A.device)
    A += loading * max(A.trace() / len(A), 1) * eye
    S = torch.linalg.solve(A, M_parallel.mT @ M_orthogonal).mT
    N = torch.linalg.inv(torch.linalg.cholesky(eye + S.mT @ S)).mT
    return (W + Q @ S) @ N, (M_parallel + M_orthogonal @ S) @ N


@needs_gpu
def test_rebase_matches_algorithm_1():
    store = make_store("fastrebase", torch.zeros(LAYERS, SLOTS, HEADS, DIM, DIM, device="cuda"))
    slots = torch.tensor(LIVE, device="cuda")
    store.compress(slice(0, LAYERS), slots, low_rank_states(rank=80, seed=5))
    generator = torch.Generator().manual_seed(6)
    store.buffer[:, slots] = torch.randn(store.buffer[:, slots].shape, generator=generator).cuda() * 0.05
    store.weights[:, slots] = torch.rand(store.weights[:, slots].shape, generator=generator).cuda()
    store.core_decay[:, slots] = 0.7
    before = [tensor.clone() for tensor in store.states]
    dense_before = store.expand(slice(0, LAYERS), slots)
    store.clean_up(torch.arange(LAYERS, device="cuda"), slots)

    core, buffer, weights, _, ranks = before
    for layer, slot, head in [(0, 3, 0), (0, 3, 1), (1, 5, 2), (1, 8, 3), (2, 3, 4), (2, 5, 5), (2, 8, 6)]:
        rank = ranks[layer, slot, head].item()
        rows = core[layer, slot, head].view(64, 2 * DIM)[:rank].double()
        old = buffer[layer, slot, head, :16].double()
        W, U = rebase_reference(
            rows[:, :DIM].mT,
            0.7 * rows[:, DIM:].mT,
            old[:, :DIM].mT,
            (old[:, DIM:] * weights[layer, slot, head, :16, None]).mT,
        )
        new = store.pool[layer, slot, head].view(64, 2 * DIM)[:rank]
        # Same state; the factors themselves may differ by a rotation between implementations.
        assert relative_error(new[:, :DIM].mT @ new[:, DIM:], W @ U.mT) < 1e-3
        assert (new[:, :DIM] @ new[:, :DIM].mT - torch.eye(rank, device="cuda")).abs().max() < 1e-3
    dense_heads = ranks[0, 0] < 0
    kept = [tensor[:, slots][:, :, ~dense_heads] for tensor in (store.buffer, store.weights)]
    assert torch.equal(kept[0][..., :4, :], buffer[:, slots][:, :, ~dense_heads][..., 16:, :])
    assert torch.equal(kept[1][..., :4], weights[:, slots][:, :, ~dense_heads][..., 16:])
    assert kept[1][..., 4:].abs().max() == 0 and store.weights[:, slots][:, :, dense_heads].abs().max() == 0
    dense_after = store.expand(slice(0, LAYERS), slots)
    assert relative_error(dense_after[:, :, dense_heads], dense_before[:, :, dense_heads]) < 1e-5


@needs_gpu
@pytest.mark.parametrize("rank", [3, 8, 24, 50])
def test_local_svd_keeps_what_is_above_the_threshold(rank):
    store = make_store("sinkstate", torch.zeros(LAYERS, SLOTS, HEADS, DIM, DIM, device="cuda"))
    slots = torch.tensor(LIVE, device="cuda")
    store.compress(slice(0, LAYERS), slots, low_rank_states(rank=rank, seed=7, decades=2))
    assert (store.ranks[:, slots] == rank).all()
    generator = torch.Generator().manual_seed(8)
    store.buffer[:, slots] = torch.randn(store.buffer[:, slots].shape, generator=generator).cuda() * 0.01
    store.weights[:, slots] = torch.rand(store.weights[:, slots].shape, generator=generator).cuda()
    store.core_decay[:, slots] = 0.7
    core, buffer, weights, _, _ = (tensor.clone() for tensor in store.states)
    store.clean_up(torch.arange(LAYERS, device="cuda"), slots)

    for layer, slot, head in [(0, 3, 0), (1, 5, 9), (2, 8, 31)]:
        rows = core[layer, slot, head].view(64, 2 * DIM)[:rank].double()
        recent = buffer[layer, slot, head].double()
        active, frozen = rows[:8] * 1.0, rows[8:]
        product = 0.7 * active[:, :DIM].mT @ active[:, DIM:]
        product += (recent[:, :DIM] * weights[layer, slot, head, :, None]).mT @ recent[:, DIM:]
        U, sigma, Vh = torch.linalg.svd(product)
        frozen_sigma = 0.7 * frozen[:, :DIM].norm(dim=1)
        threshold = 1e-3 * sigma[0]
        keep = sigma >= threshold
        expected = (U[:, keep] * sigma[keep]) @ Vh[keep] + 0.7 * frozen[:, :DIM].mT @ frozen[:, DIM:]
        expected_sigma = torch.cat([sigma[keep], frozen_sigma]).sort(descending=True).values

        new_rank = store.ranks[layer, slot, head].item()
        new = store.pool[layer, slot, head].view(64, 2 * DIM)[:new_rank]
        assert new_rank == len(expected_sigma)
        assert relative_error(new[:, :DIM].norm(dim=1), expected_sigma) < 1e-4
        assert relative_error(store.sigmas[layer, slot, head, :new_rank], expected_sigma) < 1e-4
        assert relative_error(new[:, :DIM].mT @ new[:, DIM:], expected) < 1e-4
    assert store.weights[:, slots].abs().max() == 0


def test_ranks_follow_the_papers_formulas():
    values = torch.tensor([[1.0, 0.5, 0.009, 0.0], [1.0, 1.0, 1.0, 1.0]]).view(1, 1, 2, 4)
    # Forgetting half per token: a memory of 2 tokens, so half the energy must be kept.
    # Forgetting 0.1% per token: 99.9% of the energy, which a flat spectrum reaches only in full.
    spectra = Spectra(values, torch.tensor([[0.5, 0.999]]).log())
    assert relative_ranks(spectra, 0.01).tolist() == [[[2, 4]]]
    assert calibrated_ranks(spectra, floor=1, cap=4).tolist() == [[1, 4]]
    assert calibrated_ranks(spectra, floor=1).tolist() == [[1, 0]]  # above half the directions: dense
    assert calibrated_ranks(spectra, floor=2).tolist() == [[2, 0]]
