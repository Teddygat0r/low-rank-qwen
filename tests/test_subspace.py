import dataclasses

import pytest
import torch

from lowrank_qwen.subspace import (
    BASIS_BUILDERS,
    Basis,
    allocate_ranks,
    build_basis,
    oracle_energy,
    pooled_spectrum,
    retained_energy,
)


def uniform(stats, rank):
    return allocate_ranks(stats.spectrum, rank, "uniform")


@pytest.mark.parametrize("method", ["state_pca", "input_pca", "random"])
def test_rotated_bases_are_orthonormal(tiny_stats, method):
    basis = build_basis(tiny_stats, method, uniform(tiny_stats, 5))
    gram = basis.vectors.transpose(-1, -2) @ basis.vectors
    assert torch.allclose(gram, torch.eye(5).expand_as(gram), atol=1e-5)


def test_pruning_keeps_distinct_original_coordinates(tiny_stats):
    basis = build_basis(tiny_stats, "prune", uniform(tiny_stats, 5))
    assert set(basis.vectors.unique().tolist()) == {0.0, 1.0}
    assert (basis.vectors.sum(-2) == 1).all()  # every basis vector is one coordinate
    assert (basis.vectors.sum(-1) <= 1).all()  # and no coordinate is used twice


def test_state_pca_keeps_the_most_state_energy(tiny_stats):
    ranks = uniform(tiny_stats, 5)
    energy = {m: retained_energy(tiny_stats.state_moment, build_basis(tiny_stats, m, ranks)) for m in BASIS_BUILDERS}
    for method in ("input_pca", "random", "prune"):
        assert (energy["state_pca"] >= energy[method] - 1e-9).all()
    assert (energy["state_pca"] > energy["random"]).all()


def test_full_rank_basis_keeps_all_energy(tiny_stats):
    basis = build_basis(tiny_stats, "state_pca", uniform(tiny_stats, 16))
    assert torch.allclose(retained_energy(tiny_stats.state_moment, basis), torch.ones(3, 4, dtype=torch.double))


def test_no_fixed_basis_beats_the_per_state_oracle(tiny_stats):
    ranks = uniform(tiny_stats, 5)
    oracle = oracle_energy(tiny_stats.spectrum, ranks)
    for method in BASIS_BUILDERS:
        kept_per_state = retained_energy(tiny_stats.unit_state_moment, build_basis(tiny_stats, method, ranks))
        assert (kept_per_state <= oracle + 1e-9).all()
    assert torch.allclose(
        oracle_energy(tiny_stats.spectrum, uniform(tiny_stats, 16)), torch.ones(3, 4, dtype=torch.double)
    )


def test_greedy_allocation_spends_exactly_the_budget_within_bounds(tiny_stats):
    ranks = allocate_ranks(tiny_stats.spectrum, mean_rank=6, allocation="greedy", min_rank=2, max_rank=12)
    assert ranks.sum() == 6 * ranks.numel()
    assert ranks.min() >= 2 and ranks.max() <= 12


def test_pooled_spectrum_is_what_a_fixed_basis_keeps(tiny_stats):
    spectrum = pooled_spectrum(tiny_stats)
    assert torch.allclose(spectrum.sum(-1), torch.ones(3, 4, dtype=torch.double))
    basis = build_basis(tiny_stats, "state_pca", uniform(tiny_stats, 16))
    for rank in (1, 5):
        prefix = dataclasses.replace(basis, vectors=basis.vectors[..., :rank])
        # State PCA is not fitted to unit-energy states, so it keeps at most the pooled share.
        assert (retained_energy(tiny_stats.unit_state_moment, prefix) <= spectrum[..., :rank].sum(-1) + 1e-9).all()


def test_greedy_allocation_favours_heads_with_flatter_spectra():
    concentrated = torch.tensor([0.97, 0.01, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0])
    flat = torch.full((8,), 1 / 8)
    ranks = allocate_ranks(
        torch.stack([concentrated, flat])[None], mean_rank=3, allocation="greedy", min_rank=1, max_rank=8
    )
    assert ranks.tolist() == [[1, 5]]


def test_smaller_ranks_use_a_prefix_of_the_padded_basis(tiny_stats):
    ranks = allocate_ranks(tiny_stats.spectrum, mean_rank=6, allocation="greedy", min_rank=2, max_rank=12)
    basis = build_basis(tiny_stats, "state_pca", ranks)
    assert basis.width == ranks.max()
    used = basis.vectors.abs().sum(-2) > 0
    assert (used.sum(-1) == ranks).all()
    full = build_basis(tiny_stats, "state_pca", torch.full_like(ranks, basis.width))
    assert torch.equal(
        basis.vectors[used.unsqueeze(-2).expand_as(basis.vectors)],
        full.vectors[used.unsqueeze(-2).expand_as(full.vectors)],
    )


def test_basis_round_trips_through_a_file(tiny_stats, tmp_path):
    basis = build_basis(tiny_stats, "state_pca", uniform(tiny_stats, 5), renormalize=True)
    basis.meta["rank"] = 5
    basis.save(tmp_path / "basis.safetensors")
    loaded = Basis.load(tmp_path / "basis.safetensors")
    assert loaded.layer_ids == [0, 1, 2] and loaded.meta == basis.meta and loaded.renormalize
    assert torch.equal(loaded.vectors, basis.vectors) and torch.equal(loaded.ranks, basis.ranks)
    assert torch.equal(loaded.for_layer(2), basis.vectors[2])
    assert loaded.state_bytes(value_dim=24) == 3 * 4 * 5 * 24 * 4
