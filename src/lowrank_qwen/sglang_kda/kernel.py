"""How SGLang's layers with Kimi Delta Attention reach a `sglang_states.StateStore`, whatever its format."""

from __future__ import annotations

import functools

import torch
from sglang.kernels.ops.attention.fla.kda import chunk_kda
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel

from lowrank_qwen import sglang_states


class StoreKDAKernel(TritonKDAKernel):
    """SGLang's KDA kernel interface on top of a `StateStore`; see `sglang_states.StoreGDNKernel`."""

    supports_packed_decode = supports_packed_decode_safe_gate = True

    store: sglang_states.StateStore
    prompt_states: sglang_states.PromptStates | None = None
    layer_index: int = 0  # set before every layer

    def packed_decode(self, mixed_qkv, a, b, *, A_log, dt_bias, cache_indices, num_v_heads, head_v_dim, **kwargs):
        requests = len(mixed_qkv)
        out = mixed_qkv.new_empty(1, requests, num_v_heads, head_v_dim)
        gates = a.reshape(requests, -1).contiguous(), b.reshape(requests, -1).contiguous()
        parameters = A_log.reshape(-1), dt_bias.reshape(-1)
        self.store.decode(self.layer_index, mixed_qkv.contiguous(), *gates, *parameters, cache_indices, out[0])
        return out

    def decode(self, *args, **kwargs):
        raise NotImplementedError("decoding always takes the packed path")

    def extend(self, q, k, v, g, beta, *, ssm_states, cache_indices, query_start_loc, **kwargs):
        states = self.prompt_states.layer(self.layer_index)
        output = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=states,  # overwritten with the final states
            initial_state_indices=torch.arange(len(states), device=states.device, dtype=cache_indices.dtype),
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            **{name: kwargs[name] for name in ("A_log", "dt_bias", "lower_bound", "beta_is_raw")},
        )
        self.prompt_states.finish_layer(self.layer_index)
        return output

    def target_verify(self, *args, **kwargs):
        raise NotImplementedError("speculative decoding is not supported with a custom state format")


def _without_fused_decode(forward_decode):
    """SGLang has a kernel for K3 and GLM that also does the convolution before the states and the norm after them, on dense
    states. A layer offers it the gates of that norm; if nobody takes them, the layer computes the norm itself."""

    @functools.wraps(forward_decode)
    def decode(self, layer, *args, **kwargs):
        layer._k3_onorm_gate = None
        return forward_decode(self, layer, *args, **kwargs)

    return decode


def install(name: str, make_store) -> None:
    """`sglang_states.install` for the states of Kimi Delta Attention."""
    KDAAttnBackend.forward_decode = _without_fused_decode(KDAAttnBackend.forward_decode)
    # See the same line for Qwen in `sglang_states.install`.
    KDAAttnBackend.supports_prefill_graph_extend = lambda self: False
    sglang_states.install(name, make_store, KDAAttnBackend, StoreKDAKernel)
