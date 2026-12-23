import pytest
import torch

from lowrank_qwen.formats import DENSE, ROW, formats
from lowrank_qwen.spectra import Spectra


def spectra_with_ranks(*ranks: int) -> Spectra:
    """One layer, one head per rank: that many equal singular values, and forgetting that asks for all of them."""
    values = (torch.arange(128) < torch.tensor(ranks)[:, None]).float()[None, None]
    return Spectra(values, torch.full((1, len(ranks)), 0.9999).log())


def test_sizes_count_factors_buffers_and_dense_heads():
    sizes = {name: cost.kept for name, cost in formats(spectra_with_ranks(10, 30)).items()}
    assert sizes["dense"] == DENSE == 64 * ROW
    assert sizes["adaptive-r16-rotate"] == DENSE / 4 and sizes["adaptive-r8-rotate"] == DENSE / 8
    assert sizes["dense-bf16"] == DENSE / 2 and sizes["adaptive-r16-rotate-bf16"] == DENSE / 8
    assert sizes["sinkstate"] == (20 + 8) * ROW  # mean rank, and 8 buffered tokens
    assert sizes["fastrebase"] == (20 + 20) * ROW  # 16 buffered tokens and the 4 it carries over
    # The paper counts 1.19 bytes per number for the state alone; its buffer adds 8 KiB per head.
    assert (sizes["leapquant"] - 8192) / (128 * 128) == pytest.approx(1.19, abs=0.01)


def test_heads_above_half_rank_count_as_dense():
    costs = formats(spectra_with_ranks(100))
    assert costs["sinkstate"].kept == DENSE + 8 * ROW
    assert costs["fastrebase"].kept == DENSE + 20 * ROW


def test_only_the_buffered_methods_have_clean_up_traffic():
    costs = formats(spectra_with_ranks(10))
    assert {name for name, cost in costs.items() if cost.clean_up} == {"sinkstate", "fastrebase", "leapquant"}
    assert costs["dense"].step == 2 * DENSE  # read and written back at every token
