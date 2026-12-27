"""The first cut of a prompt must survive a solver that gives up. All but the last test run without a GPU."""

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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels need a GPU")
@pytest.mark.parametrize("tokens", [1, 4])  # decoding, and checking guesses
def test_a_store_keeps_the_same_states(monkeypatch, caplog, tokens):
    """Two int8 stores cut the same prompts, one of them with a solver that gives up every time."""
    from lowrank_qwen.sglang_adaptive import cuda
    from lowrank_qwen.sglang_adaptive.guessing import GuessingStore

    monkeypatch.setattr(cuda, "ENABLED", frozenset(["decode", "fold"]))
    heads, period, everything, slots = 32, 8, slice(0, 2), torch.arange(3, device="cuda", dtype=torch.int32)
    strengths = 0.8 ** torch.arange(128, device="cuda")
    prompt = (torch.randn(2, len(slots), heads, 128, 128, device="cuda") * strengths) @ torch.linalg.qr(
        torch.randn(128, 128, device="cuda")
    )[0]
    solve = torch.linalg.eigh

    def gives_up_on_the_gpu(x):
        if x.is_cuda:
            raise torch.linalg.LinAlgError("linalg.eigh: (Batch element 509): The algorithm failed to converge")
        return solve(x)

    states = []
    for solver in (solve, gives_up_on_the_gpu):
        monkeypatch.setattr(torch.linalg, "eigh", solver)
        pool = torch.zeros(2, 4, heads, delayed.INT8_ROW, 16 + period + 1, dtype=torch.bfloat16, device="cuda")
        table = (pool, 16, 128, 128, torch.tensor([[4, 8, 16, 16] * (heads // 4)] * 2), period, "weakest", True)
        store = delayed.DelayedStore(*table) if tokens == 1 else GuessingStore(*table, tokens=tokens)
        store.first_cut = None  # the kernel in plain CUDA needs no solver
        store.compress(everything, slots, prompt.clone())
        states.append(store.expand(everything, slots).float())
    assert "first cut on the CPU" in caplog.text
    apart = (states[0] - states[1]).flatten(-2).norm(dim=-1) / prompt.flatten(-2).norm(dim=-1)
    assert apart.max() < 0.02  # both round to int8
