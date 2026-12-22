import pytest
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm, torch_recurrent_gated_delta_rule

from lowrank_qwen import adaptive
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.hf_reference import (
    compress_cached_states,
    set_adaptive_state,
    set_periodic_truncation,
    set_state_basis,
)

HEADS, KEY_DIM, VALUE_DIM = 3, 16, 12
RULES = sorted(adaptive.RULES)


def random_inputs(tokens: int, key_rank: int = KEY_DIM, seed: int = 0):
    """Raw per-token kernel inputs `[tokens, heads, ...]` in float64; keys span `key_rank` dimensions."""
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    key_space = torch.linalg.qr(randn(HEADS, KEY_DIM, KEY_DIM)).Q[..., :key_rank]
    key = torch.einsum("thr,hkr->thk", randn(tokens, HEADS, key_rank), key_space)
    g = -torch.rand(tokens, HEADS, generator=generator, dtype=torch.float64)
    beta = torch.rand(tokens, HEADS, generator=generator, dtype=torch.float64)
    return randn(tokens, HEADS, KEY_DIM), key, randn(tokens, HEADS, VALUE_DIM), g, beta


def run_factored(inputs, rank: int, rule: str):
    """Outputs `[tokens, heads, value_dim]` and the final factors of `adaptive.step` over a sequence."""
    query, key, value, g, beta = inputs
    query, key = l2norm(query) * KEY_DIM**-0.5, l2norm(key)
    left, right = (x.double() for x in adaptive.empty((HEADS,), VALUE_DIM, KEY_DIM, rank))
    outputs = []
    for t in range(len(query)):
        output, left, right = adaptive.step(left, right, query[t], key[t], value[t], g[t].exp(), beta[t], rule)
        outputs.append(output)
    return torch.stack(outputs), left, right


def run_dense(inputs, truncate_to: int | None = None):
    """The model's own kernel, token by token; optionally its state is cut to its best rank-r fit after each."""
    outputs, state = [], None
    for t in range(len(inputs[0])):
        query, key, value, g, beta = (x[None, t : t + 1] for x in inputs)
        output, state = torch_recurrent_gated_delta_rule(
            query, key, value, g, beta, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        if truncate_to is not None:
            u, s, vh = torch.linalg.svd(state.double(), full_matrices=False)
            state = (u[..., :truncate_to] * s[..., None, :truncate_to]) @ vh[..., :truncate_to, :]
        outputs.append(output[0, 0])
    return torch.stack(outputs).float(), state[0].mT.float()  # state as [heads, value_dim, key_dim]


def assert_orthonormal_or_empty(right: torch.Tensor, tolerance: float):
    gram = right.mT @ right
    filled = gram.diagonal(dim1=-2, dim2=-1) > 0.5
    expected = torch.diag_embed(filled.to(gram.dtype))
    assert (gram - expected).abs().max() < tolerance


@pytest.mark.parametrize("rule", RULES)
def test_enough_rank_reproduces_the_dense_rule(rule):
    inputs = random_inputs(tokens=10)
    outputs, left, right = run_factored(inputs, rank=12, rule=rule)
    expected_outputs, expected_state = run_dense(inputs)
    assert torch.allclose(outputs.float(), expected_outputs, atol=1e-5)
    assert torch.allclose(adaptive.expand(left, right).float(), expected_state, atol=1e-5)


@pytest.mark.parametrize("rule", RULES)
def test_keys_from_a_small_subspace_lose_nothing(rule):
    """The state of a request whose keys span 5 dimensions has rank 5, however long it runs."""
    inputs = random_inputs(tokens=60, key_rank=5)
    outputs, left, right = run_factored(inputs, rank=5, rule=rule)
    expected_outputs, expected_state = run_dense(inputs)
    assert torch.allclose(outputs.float(), expected_outputs, atol=1e-4)
    assert torch.allclose(adaptive.expand(left, right).float(), expected_state, atol=1e-4)


def test_svd_rule_is_the_best_low_rank_fit_after_every_token():
    inputs = random_inputs(tokens=40)
    outputs, left, right = run_factored(inputs, rank=5, rule="svd")
    expected_outputs, expected_state = run_dense(inputs, truncate_to=5)
    assert torch.allclose(outputs.float(), expected_outputs, atol=1e-4)
    assert torch.allclose(adaptive.expand(left, right).float(), expected_state, atol=1e-4)


def test_greedy_rule_drops_the_weakest_of_the_stored_and_the_new_direction():
    inputs = random_inputs(tokens=41)
    _, left, right = run_factored([x[:40] for x in inputs], rank=5, rule="greedy")
    query, key, value, g, beta = (x[40] for x in inputs)
    query, key = l2norm(query) * KEY_DIM**-0.5, l2norm(key)

    _, exact_left, exact_right = adaptive.step(left, right, query, key, value, g.exp(), beta, rule="svd")
    _, new_left, new_right = adaptive.step(left, right, query, key, value, g.exp(), beta, rule="greedy")
    # Untruncated state after the token: the decayed old state plus the write.
    write = beta[:, None] * (value - (adaptive.expand(left, right) * g.exp()[:, None, None] @ key[..., None])[..., 0])
    full = adaptive.expand(left, right) * g.exp()[:, None, None] + write[..., None] * key[..., None, :]

    lost = (full - adaptive.expand(new_left, new_right)).square().sum((-2, -1))
    best = (full - adaptive.expand(exact_left, exact_right)).square().sum((-2, -1))
    # It loses exactly one stored column or the new direction, whichever holds least ...
    in_basis = left * g.exp()[:, None, None] + write[..., None] * (right.mT @ key[..., None]).mT
    outside = (key - (right @ (right.mT @ key[..., None]))[..., 0]).norm(dim=-1)
    candidates = torch.cat([in_basis.square().sum(-2), (write.square().sum(-1) * outside**2)[:, None]], dim=-1)
    assert torch.allclose(lost, candidates.min(-1).values, rtol=1e-6)
    # ... which can never beat the best rank-5 fit.
    assert (lost >= best - 1e-12).all()


@pytest.mark.parametrize("rule", RULES)
def test_basis_stays_orthonormal_over_a_long_run_in_single_precision(rule):
    query, key, value, g, beta = (x.float() for x in random_inputs(tokens=600))
    query, key = l2norm(query) * KEY_DIM**-0.5, l2norm(key)
    left, right = adaptive.empty((HEADS,), VALUE_DIM, KEY_DIM, rank=6)
    for t in range(len(query)):
        _, left, right = adaptive.step(left, right, query[t], key[t], value[t], g[t].exp(), beta[t], rule)
    assert torch.isfinite(left).all()
    assert_orthonormal_or_empty(right, tolerance=1e-3)


def test_rotation_rounds_turn_the_factors_into_an_svd():
    generator = torch.Generator().manual_seed(0)
    left = torch.randn(HEADS, VALUE_DIM, 6, generator=generator, dtype=torch.float64)
    right = torch.linalg.qr(torch.randn(HEADS, KEY_DIM, 6, generator=generator, dtype=torch.float64)).Q
    state = adaptive.expand(left, right)
    nothing_new = torch.zeros(HEADS, VALUE_DIM, dtype=torch.float64), torch.zeros(HEADS, KEY_DIM, dtype=torch.float64)

    rotated_left, rotated_right = adaptive._rotate_pairs(left, right)
    assert torch.allclose(adaptive.expand(rotated_left, rotated_right), state, atol=1e-12)
    assert_orthonormal_or_empty(rotated_right, tolerance=1e-12)
    # The paired columns (0 with 5, 1 with 4, 2 with 3) are now orthogonal.
    assert (rotated_left[..., :3] * rotated_left[..., 3:].flip(-1)).sum(-2).abs().max() < 1e-12

    for _ in range(6 * 5):  # six sweeps: each takes rank - 1 rounds
        left, right = adaptive.RULES["rotate"](left, right, *nothing_new)
    assert torch.allclose(adaptive.expand(left, right), state, atol=1e-10)
    gram = left.mT @ left
    assert (gram - torch.diag_embed(gram.diagonal(dim1=-2, dim2=-1))).abs().max() < 1e-10
    singular_values = torch.linalg.svdvals(state)[..., :6]
    assert torch.allclose(gram.diagonal(dim1=-2, dim2=-1).sqrt().sort(descending=True).values, singular_values)


def test_repeated_key_adds_no_direction():
    query, key, value, g, beta = random_inputs(tokens=1)
    inputs = [x.expand(8, *x.shape[1:]) for x in (query, key, value, g, beta)]
    for rule in RULES:
        _, left, right = run_factored(inputs, rank=4, rule=rule)
        assert ((right.mT @ right).diagonal(dim1=-2, dim2=-1) > 0.5).sum(-1).eq(1).all()
        assert torch.allclose(adaptive.expand(left, right).float(), run_dense(inputs)[1], atol=1e-5)


@pytest.mark.parametrize(("iterations", "tolerance"), [(12, 1.001), (2, 2.5)])
def test_factor_approaches_the_exact_truncated_svd(iterations, tolerance):
    """With enough rounds the error is the best possible one; the default two rounds stay near it."""
    generator = torch.Generator().manual_seed(0)
    # States like the model's: a few strong directions and a long weak tail.
    spectrum = torch.logspace(0, -6, 48)
    state = (
        torch.linalg.qr(torch.randn(5, 48, 48, generator=generator)).Q
        @ torch.diag_embed(spectrum.expand(5, -1))
        @ torch.linalg.qr(torch.randn(5, 64, 64, generator=generator)).Q[:, :48]
    )
    left, right = adaptive.factor(state, rank=8, iterations=iterations)
    assert left.shape == (5, 48, 8) and right.shape == (5, 64, 8)
    assert_orthonormal_or_empty(right, tolerance=1e-4)
    error = (state - adaptive.expand(left, right)).square().sum((-2, -1))
    best = spectrum[8:].square().sum()
    assert (error < best * tolerance).all()
    # Either way only a sliver of the state is lost (the best fit loses 1%).
    assert (error < 0.02 * spectrum.square().sum()).all()


def test_factor_of_low_rank_and_empty_states():
    generator = torch.Generator().manual_seed(0)
    state = torch.randn(4, 12, 3, generator=generator) @ torch.randn(4, 3, 16, generator=generator)
    state[0] = 0
    left, right = adaptive.factor(state, rank=8)
    assert torch.allclose(adaptive.expand(left, right), state, atol=1e-4)
    assert_orthonormal_or_empty(right, tolerance=1e-4)
    assert left[0].abs().max() == 0 and right[0].abs().max() == 0
    # Three directions are filled, the other five slots stay empty.
    assert ((right[1:].mT @ right[1:]).diagonal(dim1=-2, dim2=-1) > 0.5).sum(-1).eq(3).all()


def test_configuration_names():
    config = AdaptiveState.parse("adaptive-r16-greedy")
    assert config == AdaptiveState(rank=16, rule="greedy") and config.name == "adaptive-r16-greedy"
    assert AdaptiveState.parse("state_pca-r16") is None and AdaptiveState.parse("dense") is None
    # Qwen3.5-4B: both factors of 24 x 32 heads are a quarter of the dense 48 MiB at rank 16.
    assert config.state_bytes(layers=24, heads=32, value_dim=128, key_dim=128) == 12 * 2**20
    with pytest.raises(ValueError):
        AdaptiveState.parse("adaptive-r16-magic")


# --- the same rules inside the reference model -------------------------------------------


@pytest.fixture
def tokens():
    return torch.randint(0, 200, (3, 40), generator=torch.Generator().manual_seed(2))


@pytest.fixture
def dense_logits(tiny_model, tokens):
    with torch.no_grad():
        return tiny_model(tokens).logits


@pytest.fixture
def restore_dense(tiny_model):
    yield
    set_state_basis(tiny_model, None)


@pytest.mark.parametrize("rule", RULES)
def test_full_rank_factors_reproduce_the_dense_model(tiny_model, tokens, dense_logits, restore_dense, rule):
    set_adaptive_state(tiny_model, AdaptiveState(rank=16, rule=rule))  # the tiny model's key dimension
    with torch.no_grad():
        assert torch.allclose(tiny_model(tokens).logits, dense_logits, atol=1e-4)


@pytest.mark.parametrize("rule", RULES)
def test_low_rank_factors_change_the_model(tiny_model, tokens, dense_logits, restore_dense, rule):
    # The randomly initialised model has very low-rank states; only rank 1 visibly hurts it.
    set_adaptive_state(tiny_model, AdaptiveState(rank=1, rule=rule))
    with torch.no_grad():
        assert (tiny_model(tokens).logits - dense_logits).abs().max() > 1e-3


def test_decoding_from_a_compressed_cache(tiny_model, tokens, dense_logits, restore_dense):
    """Dense prompt, state compressed once, then token-by-token decoding on the factors."""
    with torch.no_grad():
        prefix = tiny_model(tokens[:, :24], use_cache=True)
        cache, steps = prefix.past_key_values, [prefix.logits]
        compress_cached_states(cache, rank=16)
        set_adaptive_state(tiny_model, AdaptiveState(rank=16, rule="greedy"))
        for position in range(24, tokens.shape[1]):
            step = tiny_model(tokens[:, position : position + 1], past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            steps.append(step.logits)
    left, right = cache.recurrent_states[0]
    assert left.shape == (3, 4, 24, 16) and right.shape == (3, 4, 16, 16)
    assert torch.allclose(torch.cat(steps, dim=1), dense_logits, atol=5e-4)


def test_periodic_truncation(tiny_model, tokens, dense_logits, restore_dense):
    with torch.no_grad():
        set_periodic_truncation(tiny_model, rank=16, period=8)
        # `factor` works in single precision, hence the looser tolerance.
        assert torch.allclose(tiny_model(tokens).logits, dense_logits, atol=5e-4)
        set_periodic_truncation(tiny_model, rank=1, period=8)
        truncated = tiny_model(tokens).logits
    # Nothing is truncated before the first period ends.
    assert torch.allclose(truncated[:, :8], dense_logits[:, :8], atol=1e-4)
    assert (truncated - dense_logits).abs().max() > 1e-3
