"""SGLang plug-in: the recurrent states of Kimi Delta Attention (Kimi Linear) as per-request low-rank factors.

Start the server with

    SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_kda
    LOWRANK_QWEN_ADAPTIVE=adaptive-u16-rebasis-bf16-w8-r16
    LOWRANK_QWEN_RANKS=artifacts/ranks/Kimi-Linear-48B-A3B-Instruct.pt
    ... --disable-radix-cache

With LOWRANK_QWEN_CUDA=decode,fold the CUDA kernels of `sglang_adaptive.cuda` run instead of Triton's (bfloat16 only).
With LOWRANK_QWEN_WEIGHTED=1 the cuts keep what will be read most later on, by the weights in the file with the ranks, and
uneven ranks are chosen for such cuts; their write-back always runs in Triton.

The counterpart of `sglang_adaptive.gdn_adaptive` for Qwen3.5, with the same names of configurations. Built are the
`rebasis` rule in float32 and bfloat16, cut back every 4 or 8 tokens (`-w4`, `-w8`): ranks 4, 8 and 16 or
uneven ones (`store`). `adaptive-r128-rebasis-w8` cuts nothing off, and `adaptive-r64-...` keeps every state dense
next to its buffer: both must answer like the dense model.

Kimi K3 has more heads and a lower bound on its gates. Both are read from the model's configuration, but only Kimi
Linear has been run.
"""

from __future__ import annotations

import dataclasses
import logging
import os

import torch
from sglang.kernels.ops.attention.fla.kda import chunk_kda
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel

from lowrank_qwen import sglang_states
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_kda.store import KdaStore, layout

CONFIG_ENV, RANKS_ENV, WEIGHTED_ENV = "LOWRANK_QWEN_ADAPTIVE", "LOWRANK_QWEN_RANKS", "LOWRANK_QWEN_WEIGHTED"

CONFIG = AdaptiveState.parse(os.environ.get(CONFIG_ENV, ""))
if CONFIG is None or CONFIG.rule != "rebasis" or CONFIG.period not in (4, 8) or CONFIG.dtype == torch.int8:
    raise RuntimeError(f"{CONFIG_ENV}={os.environ.get(CONFIG_ENV)!r} is not built for KDA, see {__name__}")
WEIGHTED = os.environ.get(WEIGHTED_ENV, "0") == "1"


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


_dense_cache_params = KimiLinearConfig.mamba2_cache_params.fget


def _factored_cache_params(config: KimiLinearConfig):
    """State-pool layout holding the factors of every state and its buffer."""
    params = _dense_cache_params(config)
    heads, value_dim, key_dim = params.shape.temporal
    shape = dataclasses.replace(params.shape, temporal=(heads, value_dim + key_dim, CONFIG.columns))
    return dataclasses.replace(
        params, shape=shape, dtype=dataclasses.replace(params.dtype, temporal=CONFIG.dtype)
    )


def _make_store(pool: torch.Tensor, config: KimiLinearConfig) -> KdaStore:
    heads, dim = config.linear_attn_config["num_heads"], config.linear_attn_config["head_dim"]
    columns, weights = layout(CONFIG, os.environ.get(RANKS_ENV, ""), WEIGHTED, len(pool), heads)
    gate_bound = config.linear_attn_config.get("gate_lower_bound")
    logging.getLogger(__name__).info("Kernels in plain CUDA: %s", ", ".join(sorted(cuda.ENABLED)) or "none")
    return KdaStore(pool, heads, dim, dim, columns, CONFIG.period, gate_bound, weights)


KimiLinearConfig.mamba2_cache_params = property(_factored_cache_params)
KDAAttnBackend.supports_prefill_graph_extend = lambda self: False  # see the same line for Qwen in `sglang_states.install`
sglang_states.install(CONFIG.name + (", weighted" if WEIGHTED else ""), _make_store, KDAAttnBackend, StoreKDAKernel)
