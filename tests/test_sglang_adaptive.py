"""The SGLang kernels on per-request factored states must match the PyTorch reference. Needs a GPU."""

import pytest
import torch
import torch.nn.functional as F

from lowrank_qwen import adaptive

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="SGLang's GDN kernels need a GPU")

KEY_HEADS, HEADS, KEY_DIM, VALUE_DIM, RANK = 16, 32, 128, 128, 16
LENGTHS = (100, 37)  # two requests batched the way SGLang does it: concatenated along time
SLOTS = (3, 5)  # their recurrent-state slots in the pool
DECODE_STEPS = 12  # batched decode steps after the prompts, one token per request each


def packed(q, k, v) -> torch.Tensor:
    """Queries, keys and values side by side, `[requests, ...]`, as SGLang passes them when decoding."""
    return torch.cat([q.flatten(1), k.flatten(1), v.flatten(1)], dim=1)


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected).norm() / expected.norm()).item()


sglang_states = pytest.importorskip("lowrank_qwen.sglang_states")


@pytest.fixture(scope="module")
def plugin():
    patch = pytest.MonkeyPatch()
    patch.setenv("LOWRANK_QWEN_ADAPTIVE", f"adaptive-r{RANK}-greedy")
    from lowrank_qwen.sglang_adaptive import gdn_adaptive

    yield gdn_adaptive
    patch.undo()


@pytest.mark.parametrize("rule", sorted(adaptive.RULES))
def test_prefill_and_decode_match_the_reference_on_factored_states(plugin, rule):
    from sglang.srt.layers.attention.fla.fused_gdn_gating import fused_gdn_gating
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm, torch_chunk_gated_delta_rule

    generator = torch.Generator().manual_seed(1)
    prompt_tokens = sum(LENGTHS)
    tokens = prompt_tokens + DECODE_STEPS * len(LENGTHS)

    def random(*shape):
        return torch.randn(*shape, generator=generator).cuda().to(torch.bfloat16)

    # Keys that mostly live in a few directions per head, like the model's: then rank 16
    # holds nearly the whole state and the comparison does not hinge on which of many
    # equally weak directions gets dropped.
    key_space = torch.randn(KEY_HEADS, 6, KEY_DIM, generator=generator)
    k = torch.einsum("thr,hrk->thk", torch.randn(tokens, KEY_HEADS, 6, generator=generator), key_space)
    k = (k + 0.02 * torch.randn(tokens, KEY_HEADS, KEY_DIM, generator=generator)).cuda().to(torch.bfloat16)
    q = random(tokens, KEY_HEADS, KEY_DIM)
    v, a, b = random(tokens, HEADS, VALUE_DIM), random(tokens, HEADS), random(tokens, HEADS)
    A_log, dt_bias = torch.randn(HEADS, generator=generator).cuda(), torch.randn(HEADS, generator=generator).cuda()
    pool = torch.zeros(8, HEADS, VALUE_DIM + KEY_DIM, RANK, device="cuda")
    slots = torch.tensor(SLOTS, device="cuda", dtype=torch.int32)
    kernel = sglang_states.StoreGDNKernel()
    kernel.store = plugin.AdaptiveStore(pool[None], KEY_HEADS, VALUE_DIM, rule)  # a model with one such layer
    prefill = slice(0, prompt_tokens)

    def decode_positions(step):  # the tokens of both requests at one decode step
        return slice(prompt_tokens + step * len(LENGTHS), prompt_tokens + (step + 1) * len(LENGTHS))

    def stored_states():  # dense [request, head, value, key]
        return adaptive.expand(*plugin.split(pool[list(SLOTS)], VALUE_DIM))

    # --- SGLang: one batched prefill call, then batched decode steps.
    g, beta = fused_gdn_gating(A_log, a[prefill], b[prefill], dt_bias)
    kernel.prompt_states = sglang_states.PromptStates(kernel.store, slots, HEADS * VALUE_DIM * KEY_DIM * 4)
    prefill_out, _, _ = kernel.extend(
        q[None, prefill],
        k[None, prefill],
        v[None, prefill],
        g,
        beta,
        ssm_states=pool,
        cache_indices=slots,
        query_start_loc=torch.tensor([0, LENGTHS[0], prompt_tokens], device="cuda"),
    )
    prefill_states = stored_states()
    decode_out = [
        kernel.packed_decode(
            packed(q[decode_positions(step)], k[decode_positions(step)], v[decode_positions(step)]),
            a[decode_positions(step)],
            b[decode_positions(step)],
            A_log=A_log,
            dt_bias=dt_bias,
            cache_indices=slots,
            num_v_heads=HEADS,
            head_v_dim=VALUE_DIM,
        )
        for step in range(DECODE_STEPS)
    ]
    final_states = stored_states()

    # --- Reference: each request on its own, in float32.
    def gates(positions):
        decay_log = -A_log.exp() * F.softplus(a[positions].float() + dt_bias)
        return decay_log, b[positions].float().sigmoid()

    def per_value_head(x):
        return x.float().repeat_interleave(HEADS // KEY_HEADS, dim=-2)

    start = 0
    for request, length in enumerate(LENGTHS):
        positions = slice(start, start + length)
        decay_log, write_strength = gates(positions)
        expected_out, expected_state = torch_chunk_gated_delta_rule(
            per_value_head(q[None, positions]),
            per_value_head(k[None, positions]),
            v[None, positions].float(),
            decay_log[None],
            write_strength[None],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        assert relative_error(prefill_out[0, positions], expected_out[0]) < 0.02
        left, right = adaptive.factor(expected_state[0].mT, RANK)  # the reference keeps states as [key, value]
        assert relative_error(prefill_states[request], adaptive.expand(left, right)) < 0.05

        for step in range(DECODE_STEPS):
            token = prompt_tokens + step * len(LENGTHS) + request
            decay_log, write_strength = gates(token)
            query = l2norm(per_value_head(q[token])) * KEY_DIM**-0.5
            key = l2norm(per_value_head(k[token]))
            expected, left, right = adaptive.step(
                left, right, query, key, v[token].float(), decay_log.exp(), write_strength, rule
            )
            assert relative_error(decode_out[step][0, request], expected) < 0.05
        assert relative_error(final_states[request], adaptive.expand(left, right)) < 0.05
        start += length

    untouched = [slot for slot in range(pool.shape[0]) if slot not in SLOTS]
    assert pool[untouched].abs().max() == 0


@pytest.mark.parametrize("group_size", [1, 2, 5])
def test_layers_compressed_in_groups_match_layers_compressed_alone(plugin, group_size, monkeypatch):
    layers, heads, value_dim, key_dim = 5, 4, 32, 32
    state_bytes = heads * value_dim * key_dim * 4
    monkeypatch.setattr(sglang_states.PromptStates, "MAX_GROUP_BYTES", group_size * len(SLOTS) * state_bytes)
    generator = torch.Generator().manual_seed(4)
    old = torch.randn(layers, 8, heads, value_dim + key_dim, 8, generator=generator).cuda()
    written = torch.randn(layers, len(SLOTS), heads, value_dim, key_dim, generator=generator).cuda()

    pool = old.clone()
    store = plugin.AdaptiveStore(pool, key_heads=heads, value_dim=value_dim, rule="rotate")
    slots = torch.tensor(SLOTS, device="cuda", dtype=torch.int32)
    prompt_states = sglang_states.PromptStates(store, slots, state_bytes)
    assert prompt_states.group_size == group_size
    for index in range(layers):
        states = prompt_states.layer(index)
        assert relative_error(states, adaptive.expand(*plugin.split(old[index, list(SLOTS)], value_dim))) < 1e-5
        states += written[index]  # stands in for the prompt
        prompt_states.finish_layer(index)

        left, right = adaptive.factor(
            adaptive.expand(*plugin.split(old[index, list(SLOTS)], value_dim)) + written[index], rank=8
        )
        if index % group_size == group_size - 1 or index == layers - 1:
            stored = adaptive.expand(*plugin.split(pool[index, list(SLOTS)], value_dim))
            assert relative_error(stored, adaptive.expand(left, right)) < 1e-2
    untouched = [slot for slot in range(pool.shape[1]) if slot not in SLOTS]
    assert torch.equal(pool[:, untouched], old[:, untouched])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rule", ["greedy", "rotate"])
def test_fused_step_kernel_matches_the_reference_step(plugin, rule, dtype):
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    from lowrank_qwen.sglang_adaptive import kernels

    generator = torch.Generator().manual_seed(2)
    slots = torch.tensor([6, 1, -1, 2, 5], device="cuda", dtype=torch.int32)  # -1: a padding request
    live = slots >= 0
    live_slots = slots[live].long()

    def random(*shape):
        return torch.randn(*shape, generator=generator).cuda().to(torch.bfloat16)

    # Slow decay: every head keeps a state of full rank. (A head that forgets everything at each
    # token has rank one; its other columns are empty, and which empty column is overwritten
    # next is a coin toss between rounding errors.)
    A_log = (-2 + 0.3 * torch.randn(HEADS, generator=generator)).cuda()
    dt_bias = torch.randn(HEADS, generator=generator).cuda()
    pool = torch.zeros(8, HEADS, VALUE_DIM + KEY_DIM, RANK, device="cuda", dtype=dtype)
    rounding = []  # signed relative errors of the stored numbers
    for _ in range(40):  # more tokens than the rank, so columns get replaced
        q, k = random(len(slots), KEY_HEADS, KEY_DIM), random(len(slots), KEY_HEADS, KEY_DIM)
        v, a, b = random(len(slots), HEADS, VALUE_DIM), random(len(slots), HEADS), random(len(slots), HEADS)
        # Every step starts from the kernel's own factors. Compared over many steps the factors
        # would drift apart even though the states agree: where two columns are almost equally
        # strong, the rotation between them amplifies rounding differences.
        left, right = plugin.split(pool[live_slots].float(), VALUE_DIM)
        output = torch.empty(len(slots), HEADS, VALUE_DIM, dtype=torch.bfloat16, device="cuda")
        kernels.step(packed(q, k, v), a, b, A_log, dt_bias, pool, slots, output, KEY_HEADS, rule)

        query = l2norm(q[live].float().repeat_interleave(HEADS // KEY_HEADS, dim=1)) * KEY_DIM**-0.5
        key = l2norm(k[live].float().repeat_interleave(HEADS // KEY_HEADS, dim=1))
        decay = (-A_log.exp() * F.softplus(a[live].float() + dt_bias)).exp()
        expected, left, right = adaptive.step(
            left, right, query, key, v[live].float(), decay, b[live].float().sigmoid(), rule
        )
        assert relative_error(output[live], expected) < 0.01  # the kernel returns bfloat16
        assert output[~live].abs().max() == 0
        # The same state, and the same factors column for column (so also the same column order).
        stored_left, stored_right = plugin.split(pool[live_slots].float(), VALUE_DIM)
        state_error, factor_error = (1e-4, 1e-3) if dtype == torch.float32 else (0.01, 0.005)
        assert relative_error(adaptive.expand(stored_left, stored_right), adaptive.expand(left, right)) < state_error
        assert relative_error(stored_left, left) < factor_error and relative_error(stored_right, right) < factor_error
        for stored, exact in ((stored_left, left), (stored_right, right)):
            sizeable = exact.abs() > 1e-3
            rounding.append(((stored - exact) / exact)[sizeable])

    assert torch.cat(rounding).mean().abs() < 5e-5  # bfloat16 is rounded without a bias
    gram = stored_right.mT @ stored_right
    assert (gram - torch.eye(RANK, device="cuda")).abs().max() < (1e-4 if dtype == torch.float32 else 0.05)
    assert pool[[0, 3, 4, 7]].abs().max() == 0


def test_fused_gram_schmidt_matches_the_reference():
    from lowrank_qwen.sglang_adaptive import kernels

    generator = torch.Generator().manual_seed(3)
    columns = torch.randn(3, HEADS, KEY_DIM, RANK, generator=generator)
    columns[0] *= torch.logspace(0, -6, RANK)  # strongly graded columns
    columns[1, :, :, 5] = columns[1, :, :, 2] * 0.3  # a column that adds nothing
    columns[2, 0] = 0  # an empty state
    columns = columns.cuda()

    basis = kernels.gram_schmidt(columns)
    expected = adaptive._orthonormal(columns)
    assert (basis - expected).abs().max() < 1e-4
    assert basis[1, :, :, 5].abs().max() == 0 and basis[2, 0].abs().max() == 0

    states = torch.randn(4, HEADS, VALUE_DIM, 24, generator=generator) @ torch.randn(
        4, HEADS, 24, KEY_DIM, generator=generator
    )
    left, right = adaptive.factor(states.cuda(), RANK, orthonormal=kernels.gram_schmidt)
    expected_left, expected_right = adaptive.factor(states.cuda(), RANK)
    assert relative_error(adaptive.expand(left, right), adaptive.expand(expected_left, expected_right)) < 1e-3
