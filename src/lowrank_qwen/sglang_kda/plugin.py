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
from sglang.srt.configs.glm5_next import Glm5NextTextConfig
from sglang.srt.configs.kimi_linear import KimiLinearConfig  # also the text model of Kimi K3 and K3.1
from sglang.srt.distributed import get_pp_indices
from sglang.srt.runtime_context import get_parallel, linear_attn_tp_rank, linear_attn_tp_size

from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW
from lowrank_qwen.sglang_kda.kernel import install
from lowrank_qwen.sglang_kda.store import NEEDS_CUDA, KdaStore, layout

CONFIG_ENV, RANKS_ENV, WEIGHTED_ENV = "LOWRANK_QWEN_ADAPTIVE", "LOWRANK_QWEN_RANKS", "LOWRANK_QWEN_WEIGHTED"

CONFIG = AdaptiveState.parse(os.environ.get(CONFIG_ENV, ""))
if CONFIG is None or CONFIG.rule != "weakest" or CONFIG.period not in (4, 8):
    raise RuntimeError(f"{CONFIG_ENV}={os.environ.get(CONFIG_ENV)!r} is not built for KDA, see {__name__}")
WEIGHTED = os.environ.get(WEIGHTED_ENV, "0") == "1"
INT8 = CONFIG.dtype == torch.int8
if INT8 and (CONFIG.period != 8 or WEIGHTED or cuda.ENABLED != {"decode", "fold"}):
    raise RuntimeError(f"{CONFIG.name}: {NEEDS_CUDA}")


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


for _config in KimiLinearConfig, Glm5NextTextConfig:
    _config.mamba2_cache_params = property(functools.partial(_factored_cache_params, _config.mamba2_cache_params.fget))
install(CONFIG.name + (", weighted" if WEIGHTED else ""), _make_store)
