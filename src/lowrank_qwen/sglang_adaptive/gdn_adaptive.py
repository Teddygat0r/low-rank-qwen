"""SGLang plug-in: Gated DeltaNet recurrent states kept as per-request low-rank factors.

Start the server with

    SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_adaptive
    LOWRANK_QWEN_ADAPTIVE=adaptive-r16-greedy
    ... --disable-radix-cache

SGLang imports every module of its "external model package" in the process that owns the
model, before the model and its memory pools are built. Importing this module changes two
things for Qwen3.5 (the model weights and everything else stay stock):

* Each request's recurrent-state slot shrinks from `[heads, value_dim, key_dim]` to the two
  factors of `lowrank_qwen.adaptive`, stacked as `[heads, value_dim + key_dim, rank]`.
* Decoding updates the factors directly (`adaptive.step`), one token per request and step;
  the `greedy` and `rotate` rules run as one fused kernel (`kernels.step`). A prompt is
  processed by the stock kernel on dense states that exist only during that forward pass; the
  results are compressed once, many layers in one call (`PromptStates`).

No calibration and no basis file are needed. Not supported: speculative decoding, and
prefix caching of recurrent states (hence `--disable-radix-cache`). The `svd` rule calls a
solver, which cannot be recorded into a CUDA graph: add `--disable-cuda-graph` for it.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import os

import torch
import torch.nn.functional as F
from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
from sglang.srt.layers.attention.fla.chunk import chunk_gated_delta_rule
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

# The reference model's own normalisation, which is also what the stock kernels compute.
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

from lowrank_qwen import adaptive
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.sglang_adaptive import kernels

logger = logging.getLogger(__name__)

CONFIG_ENV = "LOWRANK_QWEN_ADAPTIVE"

CONFIG = AdaptiveState.parse(os.environ.get(CONFIG_ENV, ""))
if CONFIG is None:
    raise RuntimeError(f"{__name__} was loaded but {CONFIG_ENV} does not name an adaptive configuration")


def split(slots: torch.Tensor, value_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The `left` and `right` factors stored in state slots `[..., value_dim + key_dim, rank]`."""
    return slots[..., :value_dim, :], slots[..., value_dim:, :]


def join(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """State slots holding the given factors; the inverse of `split`."""
    return torch.cat([left, right], dim=-2)


class PromptStates:
    """Dense states of the prompts in one forward pass, expanded and compressed in groups of layers.

    Compressing one layer of one prompt is so little work that starting the GPU operations
    takes most of the time. Stacking the layers makes it one batch: 24 layers of one prompt
    take 0.3 ms instead of 7 ms (`scripts/step_speed.py`). The price is holding the dense
    states of a whole group at once, so groups shrink when many prompts run together.
    """

    MAX_GROUP_BYTES = 768 * 2**20  # all 24 layers for up to 16 prompts of Qwen3.5-4B

    def __init__(self, pool: torch.Tensor, slots: torch.Tensor, value_dim: int):
        """`pool` `[layers, slots, heads, value_dim + key_dim, rank]`, `slots` `[requests]`."""
        self.pool, self.slots, self.value_dim = pool, slots.long(), value_dim
        heads, key_dim = pool.shape[2], pool.shape[3] - value_dim
        layer_bytes = len(slots) * heads * value_dim * key_dim * 4
        self.group_size = max(1, min(len(pool), self.MAX_GROUP_BYTES // layer_bytes))
        self.first, self.dense = 0, None

    def layer(self, index: int) -> torch.Tensor:
        """The dense states `[requests, heads, value_dim, key_dim]` of a layer, to be updated in place."""
        if self.dense is None:
            self.first = index
            factors = self.pool[index : index + self.group_size, self.slots]  # all zero for a new request
            self.dense = adaptive.expand(*split(factors, self.value_dim)).contiguous()
        return self.dense[index - self.first]

    def finish_layer(self, index: int) -> None:
        """Compress the group into the pool once its last layer is done."""
        if index - self.first + 1 == len(self.dense):
            factors = join(*adaptive.factor(self.dense, self.pool.shape[-1], orthonormal=kernels.gram_schmidt))
            self.pool[self.first : index + 1, self.slots] = factors
            self.dense = None


class FactoredGDNKernel(TritonGDNKernel):
    """Gated DeltaNet kernels for a state pool that holds per-request factors."""

    # The packed decode kernel updates a dense state in place.
    supports_packed_decode = False

    # Set by `_forward_extend` around every layer of a prompt's forward pass.
    prompt_states: PromptStates | None = None
    layer_index: int = 0

    def decode(self, q, k, v, a, b, *, A_log, dt_bias, ssm_states, cache_indices, query_start_loc, **kwargs):
        """`q`, `k` `[1, requests, key_heads, key_dim]`, `v` `[1, requests, heads, value_dim]`, `a`, `b` `[requests, heads]`."""
        key_dim, value_dim = k.shape[-1], v.shape[-1]
        if CONFIG.rule != "svd":
            output = kernels.step(
                A_log, a, dt_bias, q[0], k[0], v[0], b, ssm_states, cache_indices, scale=key_dim**-0.5, rule=CONFIG.rule
            )
            return output[None]

        # The svd rule calls a solver, so it runs as separate PyTorch operations.
        # Each key head serves several value heads, and every value head has its own state.
        per_key_head = v.shape[2] // k.shape[2]
        query = l2norm(q[0].float()).repeat_interleave(per_key_head, dim=1) * key_dim**-0.5
        key = l2norm(k[0].float()).repeat_interleave(per_key_head, dim=1)
        decay = torch.exp(-A_log.float().exp() * F.softplus(a.float() + dt_bias.float()))
        beta = b.float().sigmoid()

        # Padding requests of a fixed-size batch carry slot -1; SGLang reserves slot 0 for them.
        slots = cache_indices.long().clamp_min(0)
        left, right = split(ssm_states[slots], value_dim)
        output, left, right = adaptive.step(left, right, query, key, v[0].float(), decay, beta, CONFIG.rule)
        ssm_states[slots] = join(left, right)
        return output[None].to(v.dtype)

    def extend(self, q, k, v, g, beta, *, ssm_states, cache_indices, query_start_loc, **kwargs):
        states = self.prompt_states.layer(self.layer_index)
        output, _, _ = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=states,  # overwritten with the final states
            initial_state_indices=torch.arange(len(states), device=states.device, dtype=cache_indices.dtype),
            cu_seqlens=query_start_loc,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
        )
        self.prompt_states.finish_layer(self.layer_index)
        # No per-chunk states are returned: there is nothing the backend could cache from them.
        return output, None, None

    def target_verify(self, *args, **kwargs):
        raise NotImplementedError("speculative decoding is not supported with factored states")


class FactoredGDNKernelDispatcher(gdn_backend.GDNKernelDispatcher):
    """Routes prefill and decode through `FactoredGDNKernel`."""

    def __init__(self, decode_backend, prefill_backend):
        super().__init__(decode_backend, prefill_backend)
        self.decode_kernel = self.extend_kernel = self.verify_kernel = FactoredGDNKernel()
        self.supports_packed_decode = False
        # SGLang only warns when an external model package fails to import and then serves
        # the stock model, so the launch script looks for this line before benchmarking.
        logger.info("Gated DeltaNet per-request low-rank state active: %s", CONFIG.name)


def _with_prompt_states(forward_extend):
    """Tell the kernel which layer of which prompts `GDNAttnBackend.forward_extend` is about to run."""

    @functools.wraps(forward_extend)
    def wrapped(self, layer, forward_batch, *args, **kwargs):
        if forward_batch.mamba_track_mask is not None:
            # SGLang would snapshot recurrent states for its prefix cache.
            raise NotImplementedError("factored states cannot be prefix-cached; start with --disable-radix-cache")
        kernel, pool = self.kernel_dispatcher.extend_kernel, self.req_to_token_pool
        kernel.layer_index = pool.mamba_map[layer.layer_id]
        if kernel.layer_index == 0:
            kernel.prompt_states = PromptStates(
                pool.mamba_pool.mamba_cache.temporal, self.forward_metadata.mamba_cache_indices, layer.head_v_dim
            )
        return forward_extend(self, layer, forward_batch, *args, **kwargs)

    return wrapped


_dense_cache_params = Qwen3_5TextConfig.mamba2_cache_params.fget


def _factored_cache_params(config: Qwen3_5TextConfig):
    """State-pool layout holding both factors of every recurrent state."""
    params = _dense_cache_params(config)
    heads, value_dim, key_dim = params.shape.temporal  # the kernels store a state as [head, value, key]
    factored = dataclasses.replace(params.shape, temporal=(heads, value_dim + key_dim, CONFIG.rank))
    return dataclasses.replace(params, shape=factored)


gdn_backend.GDNKernelDispatcher = FactoredGDNKernelDispatcher
gdn_backend.GDNAttnBackend.forward_extend = _with_prompt_states(gdn_backend.GDNAttnBackend.forward_extend)
Qwen3_5TextConfig.mamba2_cache_params = property(_factored_cache_params)
