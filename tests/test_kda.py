"""The KDA reference (`lowrank_qwen.kda`) against transformers and against itself. Runs on the CPU."""

import pytest
import torch
from transformers.models.kimi_linear import modeling_kimi_linear as kimi

from lowrank_qwen import adaptive, kda, kda_reference

KEY, VALUE = 32, 24


def random_tokens(tokens: int, *batch: int, dtype=torch.float64, fast: float = 0.1, key_dim=KEY, value_dim=VALUE):
    """Queries, keys, values, log gates and betas; a share `fast` of the gates forgets (almost) everything."""
    generator = torch.Generator().manual_seed(tokens)

    def normal(*shape):
        return torch.randn(*batch, tokens, *shape, generator=generator, dtype=torch.float64)

    query, key = (torch.nn.functional.normalize(normal(key_dim), dim=-1) for _ in range(2))
    slow = -(3 * normal(key_dim)).exp() * 1e-2
    log_decay = torch.where(torch.rand(slow.shape, generator=generator) < fast, -30.0 * normal(key_dim).abs(), slow)
    result = query * key_dim**-0.5, key, normal(value_dim), log_decay, normal().sigmoid()
    return [x.to(dtype) for x in result]


def one_by_one(inputs, state):
    outputs = []
    for t in range(inputs[0].shape[-2]):
        output, state = kda.dense_step(state, *(x[..., t, :] for x in inputs[:4]), inputs[4][..., t])
        outputs.append(output)
    return torch.stack(outputs, dim=-2), state


def relative_error(x, reference):
    return ((x - reference).norm() / reference.norm()).item()


@pytest.mark.parametrize("implementation", [kimi.recurrent_kimi_delta_attention, kimi.chunk_kimi_delta_attention])
def test_dense_step_is_what_transformers_computes(implementation):
    query, key, value, log_decay, beta = random_tokens(90, 2, 3)
    # transformers orders the dimensions as [batch, tokens, heads, ...], scales the queries itself, and keeps [key, value].
    q, k, v, g, b = (x.transpose(1, 2) for x in (query * KEY**0.5, key, value, log_decay, beta))
    theirs, state = implementation(q, k, v, g=g, beta=b, initial_state=None, output_final_state=True)
    ours, our_state = one_by_one((query, key, value, log_decay, beta), torch.zeros(2, 3, VALUE, KEY).double())
    assert relative_error(theirs.transpose(1, 2), ours) < 1e-5
    assert relative_error(state.mT, our_state) < 1e-5


@pytest.mark.parametrize("chunk", [8, 32])
def test_run_is_dense_step_token_by_token(chunk):
    inputs = random_tokens(100, 3)
    inputs[3] = kda.bounded(inputs[3], chunk)
    expected, expected_state = one_by_one(inputs, torch.zeros(3, VALUE, KEY).double())
    outputs, state = kda.run(*inputs, chunk=chunk)
    assert relative_error(outputs, expected) < 1e-12 and relative_error(state, expected_state) < 1e-12


@pytest.mark.parametrize("dtype, period, tolerance", [(torch.float64, 8, 1e-11), (torch.float32, 8, 1e-4), (torch.float32, 16, 1e-4)])
def test_buffered_state_at_full_rank_is_the_dense_one(dtype, period, tolerance):
    inputs = random_tokens(200, 4, dtype=dtype)
    inputs[3] = kda.bounded(inputs[3], period)
    expected, expected_state = one_by_one([x.double() for x in inputs], torch.zeros(4, VALUE, KEY).double())
    state = kda.Buffered.of(*(torch.zeros(4, n, KEY, dtype=dtype) for n in (VALUE, KEY)))
    outputs = []
    for t in range(200):
        output, state = kda.step(state, *(x[..., t, :] for x in inputs[:4]), inputs[4][..., t])
        outputs.append(output)
        assert state.right.isfinite().all() and state.decay.min() > 0
        if (t + 1) % period == 0:
            state = kda.fold(state, KEY)
    assert relative_error(torch.stack(outputs, dim=-2).double(), expected) < tolerance
    assert relative_error(state.expand().double(), expected_state) < tolerance


def test_run_has_the_right_derivative():
    """With channels that forget everything at once in between, which must not turn the gradient into NaN."""
    inputs = random_tokens(64, 2)
    inputs[3][..., :4] = -20  # just above the bound; real ones go down to -470
    inputs[3] = kda.bounded(inputs[3], 16)
    pull = torch.randn(2, 64, VALUE, generator=torch.Generator().manual_seed(0)).double()
    gradients = []
    for compute in (lambda *x: kda.run(*x)[0], lambda *x: one_by_one(x, torch.zeros(2, VALUE, KEY).double())[0]):
        leaves = [x.clone().requires_grad_() for x in inputs]
        (compute(*leaves) * pull).sum().backward()
        gradients.append([x.grad for x in leaves])
    for ours, expected in zip(*gradients, strict=True):
        assert relative_error(ours, expected) < 1e-9


def test_the_bound_does_not_matter():
    """What a bounded gate fails to forget is smaller than what bfloat16 can resolve."""
    inputs = random_tokens(200, 4)
    zeros = torch.zeros(4, VALUE, KEY).double()
    expected, _ = one_by_one(inputs, zeros)
    inputs[3] = kda.bounded(inputs[3].float(), 8).double()
    assert relative_error(one_by_one(inputs, zeros)[0], expected) < 1e-4


def test_fold_is_the_best_approximation():
    query, key, value, log_decay, beta = random_tokens(40, 4)
    state = kda.Buffered.of(torch.zeros(4, VALUE, 0).double(), torch.zeros(4, KEY, 0).double())
    for t in range(40):
        _, state = kda.step(state, *(x[..., t, :] for x in (query, key, value, kda.bounded(log_decay, 40))), beta[..., t])
    dense = state.expand()
    folded = kda.fold(state, 6)
    sizes = torch.linalg.svdvals(dense)
    error = (folded.expand() - dense).square().sum((-2, -1))
    torch.testing.assert_close(error, sizes[..., 6:].square().sum(-1))
    torch.testing.assert_close(folded.right.mT @ folded.right, torch.eye(6).double().expand(4, 6, 6))


def test_equal_gates_give_gated_deltanet():
    query, key, value, log_decay, beta = random_tokens(1, 5)
    per_head = log_decay[..., 0, :1]
    old = torch.randn(5, VALUE, KEY).double()
    token = query[:, 0], key[:, 0], value[:, 0]
    ours = kda.dense_step(old, *token, per_head.expand(-1, KEY), beta[:, 0])
    theirs = adaptive.dense_step(old, *token, per_head[..., 0].exp(), beta[:, 0])
    torch.testing.assert_close(ours, theirs)


@pytest.fixture(scope="module")
def tiny_kimi():
    torch.manual_seed(0)
    config = kimi.KimiLinearConfig(
        vocab_size=200, hidden_size=64, intermediate_size=96, moe_intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=2, num_experts=4, num_experts_per_token=2, kv_lora_rank=16,
        qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        linear_attn_config=dict(head_dim=16, num_heads=4, kda_layers=[1, 2, 3], full_attn_layers=[4], short_conv_kernel_size=4),
    )  # fmt: skip
    return kimi.KimiLinearForCausalLM(config).eval()


def test_own_rule_in_the_model(tiny_kimi):
    tokens = torch.randint(3, 200, (1, 100), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = tiny_kimi(tokens, use_cache=False).logits
        kda_reference.set_rule(tiny_kimi, kda_reference.dense)
        torch.testing.assert_close(tiny_kimi(tokens, use_cache=False).logits, expected, atol=1e-5, rtol=1e-4)
        everything_dense = torch.full((3, 4), 64)
        kda_reference.set_rule(tiny_kimi, kda_reference.cut_every(8, everything_dense))
        torch.testing.assert_close(tiny_kimi(tokens, use_cache=False).logits, expected, atol=1e-5, rtol=1e-4)
        errors = []
        for rank in (1, 4, 12):
            kda_reference.set_rule(tiny_kimi, kda_reference.cut_every(8, torch.full((3, 4), rank)))
            errors.append((tiny_kimi(tokens, use_cache=False).logits - expected).norm().item())
        kda_reference.set_rule(tiny_kimi, None)
    assert errors[0] > errors[1] > errors[2] > 0
