"""The replay of single states in scripts/cut_lab.py, on random numbers."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import cut_lab  # noqa: E402

STATES, LENGTH = 5, 24


@pytest.fixture
def record():
    torch.manual_seed(0)
    record = {name: torch.randn(LENGTH, STATES, 128) for name in "qkv"}
    record["k"] /= record["k"].norm(dim=-1, keepdim=True)
    record |= {"log_decay": -0.3 * torch.rand(LENGTH, STATES), "beta": torch.rand(LENGTH, STATES)}
    return record | {"g": torch.randn(2, LENGTH, STATES, 128)}


def test_blocks_equal_single_tokens(record):
    state, outputs = torch.zeros(STATES, 128, 128), []
    for t in range(LENGTH):
        state = state * record["log_decay"][t].exp()[:, None, None]
        key = record["k"][t][..., None]
        state = state + record["beta"][t][:, None, None] * (record["v"][t][..., None] - state @ key) @ key.mT
        outputs.append((state @ record["q"][t][..., None])[..., 0])
    blocked, read = torch.zeros(STATES, 128, 128), []
    for start in range(0, LENGTH, 8):
        output, kept, writes, keys = cut_lab.block(lambda x: blocked @ x, record, slice(start, start + 8))
        blocked = blocked * kept + writes @ keys.mT
        read.append(output.permute(2, 0, 1))
    torch.testing.assert_close(blocked, state, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(read), torch.stack(outputs), atol=1e-4, rtol=1e-4)


def test_cut_is_the_best_low_rank_approximation():
    torch.manual_seed(0)
    left, right = torch.randn(STATES, 128, 24), torch.randn(STATES, 128, 24)
    u, s, v = torch.linalg.svd(left @ right.mT)
    a, b = cut_lab.cut(left, right, 8)
    torch.testing.assert_close(a @ b.mT, u[..., :8] * s[:, None, :8] @ v[:, :8], atol=1e-3, rtol=1e-3)


def test_later_reads_predict_the_effect_of_an_error(record):
    """Also shows that writes only shrink an error in the state: D <- decay D (1 - beta k k^T)."""
    torch.manual_seed(1)
    start, error, effect = 7, torch.randn(STATES, 128, 128), 0
    reads = {t: reads.clone() for t, reads in cut_lab.later_reads(record, False, 8)}[start]
    predicted = ((error @ reads.to(error)) * error).sum((1, 2))
    for t in range(start + 1, LENGTH):
        before, key = error.square().sum((1, 2)), record["k"][t][..., None]
        error = record["log_decay"][t].exp()[:, None, None] * (error - record["beta"][t][:, None, None] * (error @ key) @ key.mT)
        assert (error.square().sum((1, 2)) <= before).all()
        effect = effect + (error @ record["q"][t][..., None]).square().sum((1, 2))
    torch.testing.assert_close(effect, predicted, rtol=1e-3, atol=1e-3)


def lapack_except(state: int, how: str):
    """A solver like PyTorch's on the GPU: it raises, or answers nonsense, when the matrix `state` is in the batch."""

    def solve(x):
        if how == "raises":
            raise torch.linalg.LinAlgError(f"linalg.eigh: (Batch element {state}): The algorithm failed to converge")
        values, vectors = torch.linalg.eigh(x)
        vectors[state] = float("nan") if how == "nan" else torch.eye(x.shape[-1])
        return values, vectors

    return solve


@pytest.mark.parametrize("how", ["raises", "nan", "wrong"])
def test_failures_of_the_gpu_solver_do_not_change_a_cut(monkeypatch, how):
    torch.manual_seed(0)
    left, right = torch.randn(STATES, 128, 16), torch.randn(STATES, 128, 16)
    left[1], right[1] = 0, 0  # an empty state
    right[2, :, 1:9] = right[2, :, :1]  # the same key again and again
    expected = [a @ b.mT for a, b in [cut_lab.cut(left, right, 8)]][0]
    monkeypatch.setattr(cut_lab, "eigh_failures", [])
    monkeypatch.setattr(cut_lab, "batched_eigh", lapack_except(3, how))
    a, b = cut_lab.cut(left, right, 8)
    torch.testing.assert_close(a @ b.mT, expected, atol=1e-5, rtol=1e-5)
    assert len(cut_lab.eigh_failures) == 2  # a cut solves two batches, and both failures are kept
    assert expected[3].norm() > 1


def test_states_that_are_not_finite_are_an_error():
    left = torch.randn(STATES, 128, 16)
    left[4, 0, 0] = float("inf")
    with pytest.raises(ValueError, match=r"states \[4\]"):
        cut_lab.cut(torch.ones_like(left), left, 8)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"))])
def test_a_matrix_that_the_gpu_solver_failed_on(device):
    """Layer 19, head 11 of Qwen3.5-9B: the overlaps of 8 orthonormal rows and 8 keys. PyTorch called it ill-conditioned."""
    x = torch.load(Path(__file__).parent / "data/eigh_failure.pt", weights_only=True).to(device)
    values, vectors = cut_lab.eigh(x.expand(768, -1, -1).contiguous())
    assert values[0, -1] / values[0, 0] < 250  # it is not
    torch.testing.assert_close((vectors * values[:, None]) @ vectors.mT, x.expand(768, -1, -1), atol=1e-12, rtol=0)
