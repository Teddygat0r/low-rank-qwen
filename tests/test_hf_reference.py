import pytest
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer

from lowrank_qwen.hf_reference import (
    StatsRecorder,
    choose_tokens,
    linear_attention_layers,
    set_state_basis,
    to_state_space,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from lowrank_qwen.subspace import allocate_ranks, build_basis


@pytest.fixture
def tokens():
    return torch.randint(0, 200, (3, 80), generator=torch.Generator().manual_seed(2))


def logits(model, tokens, basis=None):
    set_state_basis(model, basis)
    try:
        with torch.no_grad():
            return model(tokens).logits
    finally:
        set_state_basis(model, None)


def random_kernel_inputs(batch=2, seq=70, heads=4, key_dim=16, value_dim=24):
    generator = torch.Generator().manual_seed(3)
    query = torch.randn(batch, seq, heads, key_dim, generator=generator)
    key = torch.randn(batch, seq, heads, key_dim, generator=generator)
    value = torch.randn(batch, seq, heads, value_dim, generator=generator)
    g = -torch.rand(batch, seq, heads, generator=generator)
    beta = torch.rand(batch, seq, heads, generator=generator)
    return query, key, value, g, beta


def test_full_rank_basis_reproduces_the_dense_model(tiny_model, tiny_stats, tokens):
    full_rank = build_basis(tiny_stats, "state_pca", allocate_ranks(tiny_stats.spectrum, 16))
    assert torch.allclose(logits(tiny_model, tokens, full_rank), logits(tiny_model, tokens), atol=1e-4)


def test_renormalised_keys_and_queries_have_unit_length():
    query, key, *_ = random_kernel_inputs()
    basis = torch.linalg.qr(torch.randn(4, 16, 16, generator=torch.Generator().manual_seed(4))).Q[..., :5]
    plain_query, plain_key = to_state_space(query, key, basis)
    unit_query, unit_key = to_state_space(query, key, basis, renormalize=True)
    assert (plain_key.norm(dim=-1) < 0.99).all()
    assert torch.allclose(unit_key.norm(dim=-1), torch.ones(2, 70, 4), atol=1e-3)
    # Queries additionally carry the kernels' scale correction, sqrt(rank / key_dim).
    assert torch.allclose(unit_query.norm(dim=-1), torch.full((2, 70, 4), (5 / 16) ** 0.5), atol=1e-3)
    assert torch.allclose(unit_key, plain_key / plain_key.norm(dim=-1, keepdim=True), atol=1e-3)


def test_low_rank_basis_changes_the_model(tiny_model, tiny_stats, tokens):
    low_rank = build_basis(tiny_stats, "state_pca", allocate_ranks(tiny_stats.spectrum, 2))
    assert not torch.allclose(logits(tiny_model, tokens, low_rank), logits(tiny_model, tokens), atol=1e-2)


def test_compact_state_equals_dense_state_fed_projected_keys():
    """Running on rank-r keys is the same as running the dense rule on keys projected with P P^T."""
    query, key, value, g, beta = random_kernel_inputs()
    basis = torch.linalg.qr(torch.randn(4, 16, 16, generator=torch.Generator().manual_seed(4))).Q[..., :5]
    projector = basis @ basis.transpose(-1, -2)

    compact_query, compact_key = to_state_space(query, key, basis)
    compact_out, compact_state = torch_chunk_gated_delta_rule(
        compact_query, compact_key, value, g, beta, output_final_state=True
    )
    dense_out, dense_state = torch_chunk_gated_delta_rule(
        torch.einsum("bthk,hkj->bthj", l2norm(query), projector),
        torch.einsum("bthk,hkj->bthj", l2norm(key), projector),
        value,
        g,
        beta,
        output_final_state=True,
    )
    assert compact_state.shape == (2, 4, 5, 24)
    assert torch.allclose(compact_out, dense_out, atol=1e-5)
    # The dense state never leaves the subspace: it is the compact state expanded by the basis.
    assert torch.allclose(basis @ compact_state, dense_state, atol=1e-5)


def test_chunked_and_token_by_token_rules_agree_on_compact_states():
    query, key, value, g, beta = random_kernel_inputs()
    basis = torch.linalg.qr(torch.randn(4, 16, 16, generator=torch.Generator().manual_seed(4))).Q[..., :5]
    query, key = to_state_space(query, key, basis)
    chunk_out, chunk_state = torch_chunk_gated_delta_rule(query, key, value, g, beta, output_final_state=True)
    step_out, step_state = torch_recurrent_gated_delta_rule(
        query, key, value, g, beta, initial_state=None, output_final_state=True
    )
    assert torch.allclose(chunk_out, step_out, atol=1e-5)
    assert torch.allclose(chunk_state, step_state, atol=1e-5)


def test_cached_decoding_matches_a_full_forward_pass_under_a_basis(tiny_model, tiny_stats, tokens):
    basis = build_basis(tiny_stats, "state_pca", allocate_ranks(tiny_stats.spectrum, 4))
    expected = logits(tiny_model, tokens, basis)
    set_state_basis(tiny_model, basis)
    try:
        with torch.no_grad():
            prefix = tiny_model(tokens[:, :64], use_cache=True)
            cache, steps = prefix.past_key_values, [prefix.logits]
            for position in range(64, tokens.shape[1]):
                step = tiny_model(tokens[:, position : position + 1], past_key_values=cache, use_cache=True)
                cache = step.past_key_values
                steps.append(step.logits)
        assert cache.layers[0].recurrent_states[0].shape == (3, 4, 4, 24)
        assert torch.allclose(torch.cat(steps, dim=1), expected, atol=1e-4)
    finally:
        set_state_basis(tiny_model, None)


def test_recording_does_not_change_the_model_output(tiny_model, tokens):
    expected = logits(tiny_model, tokens)
    with StatsRecorder(tiny_model, stride=32), torch.no_grad():
        recorded = tiny_model(tokens).logits
    assert torch.allclose(recorded, expected, atol=1e-4)
    assert linear_attention_layers(tiny_model)[0].chunk_gated_delta_rule is torch_chunk_gated_delta_rule


def test_recorded_statistics(tiny_model, tiny_stats):
    layers, heads, key_dim = 3, 4, 16
    assert tiny_stats.layer_ids == [0, 1, 2]
    assert tiny_stats.state_moment.shape == tiny_stats.key_moment.shape == (layers, heads, key_dim, key_dim)
    # 6 sequences of 96 tokens with a state sampled every 32 tokens.
    assert tiny_stats.meta["num_states"] == 18 and tiny_stats.r95.shape == (18, layers, heads)
    # Keys are normalised (up to the epsilon in the norm), so their second moment has trace about one.
    key_energy = tiny_stats.key_moment.diagonal(dim1=-2, dim2=-1).sum(-1)
    assert ((key_energy > 0.95) & (key_energy <= 1 + 1e-6)).all()
    assert torch.allclose(tiny_stats.spectrum.sum(-1), torch.ones(layers, heads).double())
    assert (tiny_stats.spectrum.diff(dim=-1) <= 1e-12).all()
    assert tiny_stats.r95.min() >= 1 and tiny_stats.r95.max() <= key_dim


def test_recorded_state_moment_matches_the_states_the_model_caches(tiny_model):
    tokens = torch.randint(0, 200, (2, 64), generator=torch.Generator().manual_seed(5))
    with StatsRecorder(tiny_model, stride=64) as recorder, torch.no_grad():
        tiny_model(tokens)
    with torch.no_grad():
        layers = tiny_model(tokens, use_cache=True).past_key_values.layers
    for position, layer_id in enumerate(recorder.stats().layer_ids):
        state = layers[layer_id].recurrent_states[0]
        expected = (state @ state.transpose(-1, -2)).mean(0)
        assert torch.allclose(recorder.stats().state_moment[position].float(), expected, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("tiny_model", ["qwen4"], indirect=True)
@pytest.mark.parametrize("mask", ["sdpa", "eager"])
def test_choosing_tokens_in_parallel_changes_nothing(tiny_model, tokens, monkeypatch, mask):
    """At most 16 of the 80 tokens are attended to, first in a whole prompt and then token by token."""
    monkeypatch.setattr(tiny_model.config, "_attn_implementation", mask)
    stock, chosen = Qwen4ExpTextQSAIndexer.forward, []

    def both(self, *args):
        cache = args[3]
        ours = choose_tokens(self, *args[:3], None if cache is None else Remember(cache, self.layer_idx))
        theirs = stock(self, *args)
        chosen.append((ours, theirs))
        return theirs

    monkeypatch.setattr(Qwen4ExpTextQSAIndexer, "forward", both)
    with torch.no_grad():
        cache = tiny_model(tokens[:, :70], use_cache=True).past_key_values
        for t in range(70, 80):
            tiny_model(tokens[:, t : t + 1], past_key_values=cache, use_cache=True)
    assert len(chosen) == 11
    for ours, theirs in chosen:
        assert torch.equal(ours, theirs)
    visible = chosen[0][1] if chosen[0][1].dtype == torch.bool else chosen[0][1] == 0
    assert visible[0, 0].sum(-1).max() < 20  # the budget and an unfinished block, far from all 70


class Remember:
    """Shows `choose_tokens` the keys in a cache and one more token without writing to it."""

    def __init__(self, cache, layer: int):
        self.cache, self.layer = cache, layer

    def update_indexer(self, keys, layer):
        import copy

        return copy.deepcopy(self.cache.layers[layer]).update_indexer(keys)
