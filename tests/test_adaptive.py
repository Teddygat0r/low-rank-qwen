import pytest
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

from lowrank_qwen import adaptive, uneven
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.hf_reference import (
    compress_cached_states,
    linear_attention_layers,
    set_adaptive_state,
    set_periodic_truncation,
    set_state_basis,
    torch_recurrent_gated_delta_rule,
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


def test_weakest_rule_is_nearly_the_best_low_rank_fit():
    """Its paper reports 1.04 times the readout error of exact truncation, on random keys (at rank 15)."""
    inputs = random_inputs(tokens=120)
    exact, _ = run_dense(inputs)
    errors = {rule: (run_factored(inputs, rank=5, rule=rule)[0].float() - exact).norm() for rule in ("svd", "weakest")}
    assert errors["weakest"] < 1.05 * errors["svd"]


def test_weakest_rule_keeps_its_basis_orthonormal():
    _, _, right = run_factored(random_inputs(tokens=60), rank=6, rule="weakest")
    assert_orthonormal_or_empty(right, tolerance=1e-9)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("scale", [0.0, 1e-25, 1e-12, 1e12])
def test_extremely_small_and_large_states_in_float32(rule, scale):
    """Heads that have forgotten everything, or that hardly write, hold states of any size."""
    query, key, value, g, beta = (x.float() for x in random_inputs(tokens=20))
    query, key = l2norm(query) * KEY_DIM**-0.5, l2norm(key)
    left, right = adaptive.empty((HEADS,), VALUE_DIM, KEY_DIM, 4)
    for t in range(20):
        _, left, right = adaptive.step(left, right, query[t], key[t], scale * value[t], g[t].exp(), beta[t], rule)
        assert left.isfinite().all() and left.abs().max() <= 100 * scale
        assert_orthonormal_or_empty(right, tolerance=1e-4)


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


@pytest.mark.parametrize("rank", [2, 6, 8, 16])
def test_every_two_columns_meet_within_one_cycle_of_rounds(rank):
    columns, met = list(range(rank)), []
    for _ in range(rank - 1):
        met += [frozenset(columns[i : i + 2]) for i in range(0, rank, 2)]
        columns = [columns[i] for i in adaptive._next_round(rank)]
    assert len(met) == len(set(met)) == rank * (rank - 1) // 2
    assert columns == list(range(rank))


def test_repair_straightens_a_pair_and_keeps_the_state():
    generator = torch.Generator().manual_seed(0)
    left = torch.randn(HEADS, VALUE_DIM, 5, generator=generator, dtype=torch.float64)
    right = torch.linalg.qr(torch.randn(HEADS, KEY_DIM, 5, generator=generator, dtype=torch.float64)).Q
    bent = right + 1e-3 * torch.randn(HEADS, KEY_DIM, 5, generator=generator, dtype=torch.float64)
    new_left, new_right = adaptive._repair_pairs(left, bent)
    assert torch.allclose(adaptive.expand(new_left, new_right), adaptive.expand(left, bent), atol=1e-4)
    for pair in ([0, 1], [2, 3], [4]):  # the last column of an odd rank only gets its length back
        assert_orthonormal_or_empty(new_right[..., pair], tolerance=1e-4)


def test_repairing_the_columns_in_turn_restores_the_basis_and_keeps_the_state():
    generator = torch.Generator().manual_seed(0)
    right = torch.linalg.qr(torch.randn(20, 32, 6, generator=generator)).Q
    left = torch.randn(20, 24, 6, generator=generator)
    left[:, :, 4], right[:, :, 4] = 0, 0  # an empty column
    bent = right + 1e-3 * torch.randn(right.shape, generator=generator) * (right != 0)
    new_left, new_right = left, bent
    for turn in range(6):
        new_left, new_right = adaptive._repair_column(new_left, new_right, turn)
    assert_orthonormal_or_empty(new_right, tolerance=1e-4)
    assert new_left[..., 4].abs().max() == 0 and new_right[..., 4].abs().max() == 0
    assert relative_difference(adaptive.expand(new_left, new_right), adaptive.expand(left, bent)) < 1e-4


def relative_difference(x: torch.Tensor, y: torch.Tensor) -> float:
    return ((x - y).norm() / y.norm()).item()


def turn_of(rule: str, dtype: torch.dtype, t: int) -> int | None:
    return t if AdaptiveState(6, rule, dtype).repairs_in_turn else None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rule", ["greedy", "rotate", "weakest"])
def test_basis_stays_orthonormal_when_keys_hardly_leave_it(rule, dtype):
    """Real keys mostly repeat known directions; what they add is small and full of rounding errors."""
    torch.manual_seed(0)
    query, key, value, g, beta = (x.float() for x in random_inputs(tokens=800, key_rank=4))
    query, key = l2norm(query) * KEY_DIM**-0.5, l2norm(l2norm(key) + 0.003 * torch.randn_like(key))
    decay = (0.01 * g).exp()  # slow forgetting, so errors have time to add up
    left, right = adaptive.empty((HEADS,), VALUE_DIM, KEY_DIM, rank=6)
    state = torch.zeros(HEADS, VALUE_DIM, KEY_DIM, dtype=torch.float64)
    for t in range(len(query)):
        turn = turn_of(rule, dtype, t)
        _, left, right = adaptive.step(left, right, query[t], key[t], value[t], decay[t], beta[t], rule, turn)
        left, right = adaptive.round_factors(left, dtype), adaptive.round_factors(right, dtype)
        state = state * decay[t, :, None, None]
        write = beta[t, :, None] * (value[t] - (state @ key[t, ..., None].double())[..., 0])
        state = state + write[..., None] * key[t, :, None, :]
    assert_orthonormal_or_empty(right, tolerance=1e-5 if dtype == torch.float32 else 0.02)
    lost = (adaptive.expand(left, right) - state).norm()
    best = torch.linalg.svdvals(state)[:, 6:].norm()  # of any rank-6 fit
    assert lost < 2 * best


@pytest.mark.parametrize("rule", ["greedy", "rotate", "weakest"])
def test_bf16_rounding_noise_is_not_taken_for_new_directions(rule):
    """Heads with keys from a few directions leave columns empty, which even the weakest noise could fill."""
    torch.manual_seed(0)
    heads, dim, rank = 128, 64, 16
    key_space = (
        torch.linalg.qr(torch.randn(heads, dim, dim)).Q
        * (torch.arange(dim) < torch.arange(heads)[:, None] % 8 + 1)[:, None]
    )
    left, right = adaptive.empty((heads,), dim, dim, rank)
    for t in range(400):
        key = l2norm(l2norm((key_space @ torch.randn(heads, dim, 1))[..., 0]) + 2e-5 * torch.randn(heads, dim))
        decay, beta = torch.full((heads,), 0.999), torch.full((heads,), 0.5)
        turn = turn_of(rule, torch.bfloat16, t)
        _, left, right = adaptive.step(left, right, key, key, torch.randn(heads, dim), decay, beta, rule, turn)
        left, right = (adaptive.round_factors(x, torch.bfloat16) for x in (left, right))
    assert_orthonormal_or_empty(right, tolerance=0.02)


@pytest.mark.parametrize("reach", [0.02, 0.05, 0.2, 1.0])
def test_a_step_does_not_amplify_errors_of_the_basis(reach):
    """Keys that `reach` a little out of a slightly bent basis must not add a more bent direction."""
    torch.manual_seed(0)
    heads, dim, rank = 256, 128, 16
    exact = torch.linalg.qr(torch.randn(heads, dim, rank + 1)).Q
    right = exact[..., :rank] @ (torch.eye(rank) + 0.01 * torch.randn(heads, rank, rank))
    inside = (exact[..., :rank] @ l2norm(torch.randn(heads, rank))[..., None])[..., 0]
    key = l2norm(inside + reach * exact[..., rank])
    left = 1e-3 * torch.randn(heads, dim, rank)  # weak, so that any new direction replaces a column
    one = torch.ones(heads)
    _, _, stepped = adaptive.step(left, right, key, key, torch.randn(heads, dim), one, one, "rotate")

    def bend(columns):
        return torch.linalg.matrix_norm(columns.mT @ columns - torch.eye(rank), 2)

    assert bend(stepped).max() < 1.2 * bend(right).max()


def test_rotation_rounds_turn_the_factors_into_an_svd():
    generator = torch.Generator().manual_seed(0)
    left = torch.randn(HEADS, VALUE_DIM, 6, generator=generator, dtype=torch.float64)
    right = torch.linalg.qr(torch.randn(HEADS, KEY_DIM, 6, generator=generator, dtype=torch.float64)).Q
    state = adaptive.expand(left, right)
    nothing_new = torch.zeros(HEADS, VALUE_DIM, dtype=torch.float64), torch.zeros(HEADS, KEY_DIM, dtype=torch.float64)

    rotated_left, rotated_right = adaptive._rotate_pairs(left, right)
    assert torch.allclose(adaptive.expand(rotated_left, rotated_right), state, atol=1e-12)
    assert_orthonormal_or_empty(rotated_right, tolerance=1e-12)
    # The paired columns (0 with 1, 2 with 3, 4 with 5) are now orthogonal.
    assert (rotated_left[..., ::2] * rotated_left[..., 1::2]).sum(-2).abs().max() < 1e-12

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
    # Rank 15 of the ReBasis paper stores its work column too.
    paper = AdaptiveState.parse("adaptive-r15")
    assert paper.columns == 16 and paper.state_bytes(layers=24, heads=32, value_dim=128, key_dim=128) == 12 * 2**20
    with pytest.raises(ValueError):
        AdaptiveState.parse("adaptive-r16-magic")
    with pytest.raises(ValueError):
        AdaptiveState.parse("adaptive-r16-svd-bf16")

    assert AdaptiveState.parse("adaptive-r16-bf16").repairs_in_turn
    assert not AdaptiveState.parse("adaptive-r16").repairs_in_turn

    half = AdaptiveState.parse("adaptive-r16-greedy-bf16")
    assert half == AdaptiveState(16, "greedy", torch.bfloat16) and half.name == "adaptive-r16-greedy-bf16"
    assert half.state_bytes(layers=24, heads=32, value_dim=128, key_dim=128) == 6 * 2**20


def test_bf16_factors_are_rounded_to_a_neighbour_and_right_on_average():
    torch.manual_seed(0)
    x = torch.cat([torch.randn(200_000), torch.zeros(10), torch.tensor([1.5, -0.375])])
    assert torch.equal(adaptive.round_factors(x, torch.float32), x)
    stored = adaptive.round_factors(x, torch.bfloat16)
    assert torch.equal(stored.bfloat16().float(), stored)  # nothing is lost by storing it
    assert ((stored - x).abs() <= x.abs() * 2**-7).all()
    assert torch.equal(stored[-12:], x[-12:])  # numbers that fit, zero among them, stay
    bias = ((stored - x)[:-12] / x[:-12]).mean()
    assert abs(bias) < 5e-5  # 1% of a rounding step


def test_rounding_leaves_the_shared_random_numbers_alone():
    before = torch.get_rng_state()
    first, second = (adaptive.round_factors(torch.full((1000,), 1 / 3), torch.bfloat16) for _ in range(2))
    assert torch.equal(torch.get_rng_state(), before)
    assert not torch.equal(first, second)


def test_slow_forgetting_survives_bf16():
    torch.manual_seed(0)
    start = 1 + torch.rand(10_000)
    nearest = random = start.bfloat16().float()
    for _ in range(1000):
        nearest = (nearest * 0.9985).bfloat16().float()
        random = adaptive.round_factors(random * 0.9985, torch.bfloat16)
    expected = start.mean().item() * 0.9985**1000
    assert random.mean().item() == pytest.approx(expected, rel=0.01)
    assert nearest.mean() > 3 * expected  # why `round_factors` does not simply round to the nearest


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
        config = AdaptiveState(rank=16, rule="greedy")
        compress_cached_states(tiny_model, cache, config)
        set_adaptive_state(tiny_model, config)
        for position in range(24, tokens.shape[1]):
            step = tiny_model(tokens[:, position : position + 1], past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            steps.append(step.logits)
    [(left, right)] = cache.layers[0].recurrent_states[0]
    assert left.shape == (3, 4, 24, 16) and right.shape == (3, 4, 16, 16)
    assert torch.allclose(torch.cat(steps, dim=1), dense_logits, atol=5e-4)


def test_uneven_ranks(tiny_model, tokens, dense_logits, restore_dense, tmp_path, monkeypatch):
    """Heads at the full rank (16 here) or dense lose nothing; at rank 1 the model changes."""
    layers = len(linear_attention_layers(tiny_model))
    heads = tiny_model.config.linear_num_value_heads
    columns = torch.tensor([16, uneven.DENSE]).repeat(layers, heads // 2)
    monkeypatch.setattr(uneven, "cost_file", lambda model: None)  # nobody measured the tiny model
    monkeypatch.setattr(uneven, "load_columns", lambda path, average, layers, heads, period, rank_16: columns)
    config = AdaptiveState.parse("adaptive-u40")
    with torch.no_grad():
        set_adaptive_state(tiny_model, config)
        assert torch.allclose(tiny_model(tokens).logits, dense_logits, atol=5e-4)

        set_state_basis(tiny_model, None)
        prefix = tiny_model(tokens[:, :24], use_cache=True)
        cache, steps = prefix.past_key_values, [prefix.logits]
        compress_cached_states(tiny_model, cache, config)
        set_adaptive_state(tiny_model, config)
        for position in range(24, tokens.shape[1]):
            step = tiny_model(tokens[:, position : position + 1], past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            steps.append(step.logits)
        assert torch.allclose(torch.cat(steps, dim=1), dense_logits, atol=5e-4)
        (left, right), (dense,) = cache.layers[0].recurrent_states[0]
        assert left.shape[1] == dense.shape[1] == heads // 2 and right.shape[-1] == 16
        assert dense.shape[-2:] == (left.shape[-2], right.shape[-2])

        columns[columns == 16], columns[:, 1:] = 1, 1
        set_adaptive_state(tiny_model, config)
        changed = (tiny_model(tokens).logits - dense_logits).abs().max()
    assert changed > 1e-3


def test_states_cut_back_every_few_tokens(tiny_model, tokens, dense_logits, restore_dense):
    config = AdaptiveState.parse("adaptive-r8-w8")
    assert config.name == "adaptive-r8-w8" and config.columns == 16
    assert AdaptiveState.parse("adaptive-u12-bf16-w4") == AdaptiveState(12, "weakest", torch.bfloat16, True, 4)
    with torch.no_grad():
        set_adaptive_state(tiny_model, config)
        delayed = (tiny_model(tokens).logits - dense_logits).abs()
        set_adaptive_state(tiny_model, AdaptiveState(rank=8, rule="weakest"))
        every_token = (tiny_model(tokens).logits - dense_logits).abs()
    # Exact up to the first cut, and no worse than a cut at every token after it.
    assert delayed[:, :8].max() < 5e-4
    assert delayed.max() < 1.5 * every_token.max() + 5e-4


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
