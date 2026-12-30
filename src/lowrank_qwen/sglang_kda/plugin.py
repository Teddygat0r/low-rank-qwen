"""SGLang plug-in: the recurrent states of Kimi Delta Attention as per-request low-rank factors.

For Kimi Linear, Kimi K3 and K3.1, and GLM-5.3-Flash. `python -m lowrank_qwen.serve` sets all of this:

    SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_kda
    LOWRANK_QWEN_ADAPTIVE=adaptive-u16-bf16-w8-r16
    LOWRANK_QWEN_RANKS=artifacts/ranks/Kimi-K3.pt
    ... --disable-radix-cache

With LOWRANK_QWEN_CUDA=decode,fold the CUDA kernels of `sglang_adaptive.cuda` run instead of Triton's (bfloat16 and int8).
With LOWRANK_QWEN_WEIGHTED=1 the cuts keep what will be read most later on, by the weights in the file with the ranks, and
uneven ranks are chosen for such cuts; their write-back always runs in Triton.

The counterpart of `sglang_adaptive.gdn_adaptive` for Qwen3.5, with the same names of configurations. Built are the
`weakest` rule in float32 and bfloat16, cut back every 4 or 8 tokens (`-w4`, `-w8`): ranks 4, 8 and 16 or
uneven ones (`store`). `adaptive-u16-int8-w8-r16` keeps them in int8, except for the strongest directions and the keys
in the buffer; only the CUDA kernels can do that, every 8 tokens and without weights. `adaptive-r128-w8` cuts nothing
off, and `adaptive-r64-...` keeps every state dense next to its buffer: both must answer like the dense model.

The number of heads and the lower bound on the gates (K3, GLM) come from the model's configuration. If several GPUs share the
model, each holds the states of some heads (`--tp-size`) or layers (`--pp-size`) and finds their ranks in the same file.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import os

import torch
from sglang.kernels.ops.attention.fla.kda import chunk_kda
from sglang.srt.configs.glm5_next import Glm5NextTextConfig
from sglang.srt.configs.kimi_linear import KimiLinearConfig  # also the text model of Kimi K3 and K3.1
from sglang.srt.distributed import get_pp_indices
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.srt.runtime_context import get_parallel, linear_attn_tp_rank, linear_attn_tp_size

from lowrank_qwen import sglang_states
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW
from lowrank_qwen.sglang_kda.store import NEEDS_CUDA, KdaStore, layout

CONFIG_ENV, RANKS_ENV, WEIGHTED_ENV = "LOWRANK_QWEN_ADAPTIVE", "LOWRANK_QWEN_RANKS", "LOWRANK_QWEN_WEIGHTED"

CONFIG = AdaptiveState.parse(os.environ.get(CONFIG_ENV, ""))
if CONFIG is None or CONFIG.rule != "weakest" or CONFIG.period not in (4, 8):
    raise RuntimeError(f"{CONFIG_ENV}={os.environ.get(CONFIG_ENV)!r} is not built for KDA, see {__name__}")
WEIGHTED = os.environ.get(WEIGHTED_ENV, "0") == "1"
INT8 = CONFIG.dtype == torch.int8
if INT8 and (CONFIG.period != 8 or WEIGHTED or cuda.ENABLED != {"decode", "fold"}):
    raise RuntimeError(f"{CONFIG.name}: {NEEDS_CUDA}")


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


@functools.cache
def _rows_of_slot(all_layers: tuple[int, ...], model_layers: int, all_heads: int, tp_size: int, pp_size: int) -> int:
    """Rows of the pool per layer and slot in int8. States of full size take more than the others, and how many there
    are differs between the GPUs. All of them must have the same number of slots, so all make room for the one that needs
    most."""
    heads, needed = all_heads // tp_size, []
    for stage in range(pp_size):
        start, end = get_pp_indices(model_layers, stage, pp_size)
        layers = [i for i, layer in enumerate(all_layers) if start <= layer < end]
        for first in range(0, all_heads, heads) if layers else ():
            part = slice(layers[0], layers[-1] + 1), slice(first, first + heads)
            columns, _ = layout(CONFIG, os.environ.get(RANKS_ENV, ""), WEIGHTED, len(all_layers), all_heads, part)
            needed.append(KdaStore.rows_of_slot(columns, CONFIG.rank * heads, CONFIG.period, True))
    return max(needed)


def _factored_cache_params(dense_cache_params, config):
    """State-pool layout holding the factors of every state and its buffer."""
    params = dense_cache_params(config)
    heads, value_dim, key_dim = params.shape.temporal
    if INT8:  # packed into bfloat16 numbers
        sizes = config.num_hidden_layers, config.linear_attn_config["num_heads"], linear_attn_tp_size()
        rows = _rows_of_slot(tuple(config.linear_layer_ids), *sizes, get_parallel().pp_size)
        temporal, dtype = (1, INT8_ROW, rows), torch.bfloat16
    else:
        temporal, dtype = (heads, value_dim + key_dim, CONFIG.columns), CONFIG.dtype
    shape = dataclasses.replace(params.shape, temporal=temporal)
    return dataclasses.replace(params, shape=shape, dtype=dataclasses.replace(params.dtype, temporal=dtype))


def _make_store(pool: torch.Tensor, config: KimiLinearConfig | Glm5NextTextConfig, layer_ids: list[int]) -> KdaStore:
    all_heads, dim = config.linear_attn_config["num_heads"], config.linear_attn_config["head_dim"]
    heads, all_layers = all_heads // linear_attn_tp_size(), config.linear_layer_ids
    first_head, first_layer = heads * linear_attn_tp_rank(), all_layers.index(layer_ids[0])
    part = slice(first_layer, first_layer + len(layer_ids)), slice(first_head, first_head + heads)
    assert all_layers[part[0]] == layer_ids and len(pool) == len(layer_ids), (all_layers, layer_ids)
    columns, weights = layout(CONFIG, os.environ.get(RANKS_ENV, ""), WEIGHTED, len(all_layers), all_heads, part)
    gate_bound = config.linear_attn_config.get("gate_lower_bound")
    logging.getLogger(__name__).info("Kernels in plain CUDA: %s", ", ".join(sorted(cuda.ENABLED)) or "none")
    return KdaStore(pool, heads, dim, dim, columns, CONFIG.period, gate_bound, weights, INT8)


def _without_fused_decode(forward_decode):
    """SGLang has a kernel for K3 and GLM that also does the convolution before the states and the norm after them, on dense
    states. A layer offers it the gates of that norm; if nobody takes them, the layer computes the norm itself."""

    @functools.wraps(forward_decode)
    def decode(self, layer, *args, **kwargs):
        layer._k3_onorm_gate = None
        return forward_decode(self, layer, *args, **kwargs)

    return decode


for _config in KimiLinearConfig, Glm5NextTextConfig:
    _config.mamba2_cache_params = property(functools.partial(_factored_cache_params, _config.mamba2_cache_params.fget))
KDAAttnBackend.forward_decode = _without_fused_decode(KDAAttnBackend.forward_decode)
KDAAttnBackend.supports_prefill_graph_extend = lambda self: (
    False
)  # see the same line for Qwen in `sglang_states.install`
sglang_states.install(CONFIG.name + (", weighted" if WEIGHTED else ""), _make_store, KDAAttnBackend, StoreKDAKernel)
