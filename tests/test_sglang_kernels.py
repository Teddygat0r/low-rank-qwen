"""The SGLang kernels on compact states must match the PyTorch reference. Needs a GPU."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="SGLang's GDN kernels need a GPU")

KEY_HEADS, HEADS, KEY_DIM, VALUE_DIM, RANK = 16, 32, 128, 128, 16
LENGTHS = (100, 37)  # two requests batched the way SGLang does it: concatenated along time
SLOTS = (3, 5)  # their recurrent-state slots in the pool


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected).norm() / expected.norm()).item()


@pytest.fixture(scope="module")
def basis(tmp_path_factory):
    from lowrank_qwen.subspace import Basis

    vectors = torch.linalg.qr(torch.randn(1, HEADS, KEY_DIM, KEY_DIM, generator=torch.Generator().manual_seed(0))).Q
    path = tmp_path_factory.mktemp("basis") / "basis.safetensors"
    Basis(layer_ids=[0], vectors=vectors[..., :RANK], ranks=torch.full((1, HEADS), RANK)).save(path)
    return path


@pytest.fixture(scope="module")
def kernel(basis):
    patch = pytest.MonkeyPatch()
    patch.setenv("LOWRANK_QWEN_BASIS", str(basis))
    from lowrank_qwen.sglang_ext import gdn_subspace

    kernel = gdn_subspace.SubspaceGDNKernel()
    kernel.basis = gdn_subspace.BASIS.for_layer(0).cuda()
    yield kernel
    patch.undo()


@pytest.mark.parametrize("renormalize", [False, True])
def test_prefill_and_decode_match_the_reference_on_compact_states(kernel, renormalize, monkeypatch):
    from lowrank_qwen.sglang_ext import gdn_subspace

    monkeypatch.setattr(gdn_subspace.BASIS, "renormalize", renormalize)
    from sglang.srt.layers.attention.fla.fused_gdn_gating import fused_gdn_gating
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    from lowrank_qwen.hf_reference import to_state_space

    generator = torch.Generator().manual_seed(1)
    tokens = sum(LENGTHS) + len(LENGTHS)  # prefill tokens plus one decoded token per request

    def random(*shape):
        return torch.randn(*shape, generator=generator).cuda().to(torch.bfloat16)

    q, k = random(tokens, KEY_HEADS, KEY_DIM), random(tokens, KEY_HEADS, KEY_DIM)
    v, a, b = random(tokens, HEADS, VALUE_DIM), random(tokens, HEADS), random(tokens, HEADS)
    A_log, dt_bias = torch.randn(HEADS, generator=generator).cuda(), torch.randn(HEADS, generator=generator).cuda()
    pool = torch.zeros(8, HEADS, VALUE_DIM, RANK, device="cuda")  # SGLang stores states as [head, value, key]
    slots = torch.tensor(SLOTS, device="cuda", dtype=torch.int32)
    prefill, decode = slice(0, sum(LENGTHS)), slice(sum(LENGTHS), tokens)

    # --- SGLang: one batched prefill call, then one batched decode step.
    g, beta = fused_gdn_gating(A_log, a[prefill], b[prefill], dt_bias)
    prefill_out, _, _ = kernel.extend(
        q[None, prefill],
        k[None, prefill],
        v[None, prefill],
        g,
        beta,
        ssm_states=pool,
        cache_indices=slots,
        query_start_loc=torch.tensor([0, LENGTHS[0], sum(LENGTHS)], device="cuda"),
    )
    prefill_states = pool[list(SLOTS)].transpose(-1, -2).clone()  # reference layout: [head, key, value]
    decode_out = kernel.decode(
        q[None, decode],
        k[None, decode],
        v[None, decode],
        a[decode],
        b[decode],
        A_log=A_log,
        dt_bias=dt_bias,
        ssm_states=pool,
        cache_indices=slots,
        query_start_loc=torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32),
    )

    # --- Reference: each request on its own, in float32.
    def reference_inputs(positions):
        query, key = (x[None, positions].float().repeat_interleave(HEADS // KEY_HEADS, dim=2) for x in (q, k))
        query, key = to_state_space(query, key, kernel.basis, renormalize)
        decay = -A_log.exp() * F.softplus(a[None, positions].float() + dt_bias)
        return query, key, v[None, positions].float(), decay, b[None, positions].float().sigmoid()

    start = 0
    for request, length in enumerate(LENGTHS):
        positions = slice(start, start + length)
        expected_out, expected_state = torch_chunk_gated_delta_rule(
            *reference_inputs(positions), output_final_state=True
        )
        assert relative_error(prefill_out[0, positions], expected_out[0]) < 0.02
        assert relative_error(prefill_states[request], expected_state[0]) < 0.02

        token = slice(sum(LENGTHS) + request, sum(LENGTHS) + request + 1)
        expected_out, expected_state = torch_recurrent_gated_delta_rule(
            *reference_inputs(token), initial_state=prefill_states[request][None], output_final_state=True
        )
        assert relative_error(decode_out[0, request], expected_out[0, 0]) < 0.02
        assert relative_error(pool[SLOTS[request]].transpose(-1, -2), expected_state[0]) < 0.02
        start += length

    untouched = [slot for slot in range(pool.shape[0]) if slot not in SLOTS]
    assert pool[untouched].abs().max() == 0
