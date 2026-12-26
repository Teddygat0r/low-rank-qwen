"""The first cut of a prompt must survive a solver that gives up. Runs without a GPU."""

import pytest
import torch

pytest.importorskip("lowrank_qwen.sglang_states")
delayed = pytest.importorskip("lowrank_qwen.sglang_adaptive.delayed")


@pytest.fixture
def solver_that_fails_once(monkeypatch):
    solve, calls = torch.linalg.eigh, []

    def eigh(x):
        calls.append(x)
        if len(calls) == 1:
            raise torch.linalg.LinAlgError("linalg.eigh: (Batch element 509): The algorithm failed to converge")
        return solve(x)

    monkeypatch.setattr(torch.linalg, "eigh", eigh)
    return calls


def test_a_second_solver_takes_over(solver_that_fails_once):
    left = torch.randn(64, 128, 16) * 0.5 ** torch.arange(16)
    overlaps = left.mT @ left
    turn = delayed._eigenvectors(overlaps)
    assert len(solver_that_fails_once) == 2
    assert torch.allclose(turn.mT @ turn, torch.eye(16).expand(64, -1, -1), atol=1e-5)
    strengths = (left @ turn).norm(dim=1)
    assert (strengths[:, 0] == strengths.amax(1)).all()


def test_numbers_that_are_not_finite_are_still_an_error(solver_that_fails_once):
    with pytest.raises(torch.linalg.LinAlgError):
        delayed._eigenvectors(torch.full((2, 4, 4), float("nan")))
