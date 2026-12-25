"""SGLang plug-in: Gated DeltaNet recurrent states stored in a fixed low-rank subspace.

Start the server with

    SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_ext
    LOWRANK_QWEN_BASIS=/path/to/basis.safetensors

SGLang imports every module of its "external model package" in the process that owns the
model, before the model and its memory pools are built. Importing this module changes two
things for Qwen3.5 (the model weights and everything else stay stock):

* Each request's recurrent-state slot shrinks from `[heads, value_dim, key_dim]` to
  `[heads, value_dim, rank]` per linear-attention layer.
* The Gated DeltaNet kernels receive keys and queries expressed in each head's basis
  (SPARE, arXiv 2611.07552, Eq. 10), so the unchanged recurrence runs directly on the
  compact state (Eq. 11). Nothing is ever expanded back to `key_dim`.

Speculative decoding is not supported: its verify kernel is not routed through the basis.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import os

import torch
from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)
from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

from lowrank_qwen.subspace import Basis

logger = logging.getLogger(__name__)

BASIS_ENV = "LOWRANK_QWEN_BASIS"

if BASIS_ENV not in os.environ:
    raise RuntimeError(f"{__name__} was loaded but {BASIS_ENV} does not point to a basis file")
BASIS = Basis.load(os.environ[BASIS_ENV])


@functools.cache
def _layer_basis(layer_id: int, device: torch.device) -> torch.Tensor:
    """`[heads, key_dim, rank]` float32 basis of one linear-attention layer."""
    return BASIS.for_layer(layer_id).to(device, torch.float32)


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    # Same formula and epsilon as the normalisation inside the stock kernels.
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


class SubspaceGDNKernel(TritonGDNKernel):
    """Gated DeltaNet kernels whose recurrent state lives in the running layer's basis.

    The stock kernels L2-normalise keys and queries internally. Here that happens up front,
    followed by the projection, and the kernels then run on `rank`-dimensional keys with
    their own normalisation switched off.
    """

    # The packed decode kernel reads keys and queries straight out of the convolution
    # output, leaving no place to project them.
    supports_packed_decode = False

    basis: torch.Tensor
    """Basis of the layer being processed; set by the backend before every kernel call."""

    def _to_state_space(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Project `[1, tokens, key_heads, key_dim]` keys and queries to `[1, tokens, heads, rank]`.

        Also returns the query scale. The kernels default to `1 / sqrt(last dimension)`, but
        the model was trained with `1 / sqrt(key_dim)`, which must be kept.
        """
        heads, key_dim, _ = self.basis.shape
        # Each key head serves several value heads, and every value head has its own state
        # and therefore its own basis.
        per_key_head = heads // q.shape[2]
        q = _l2norm(q.float()).repeat_interleave(per_key_head, dim=2)
        k = _l2norm(k.float()).repeat_interleave(per_key_head, dim=2)
        # The kernels index keys and queries by raw pointer arithmetic, so they must be laid
        # out contiguously; einsum may return a permuted view.
        q = torch.einsum("bthk,hkr->bthr", q, self.basis).contiguous()
        k = torch.einsum("bthk,hkr->bthr", k, self.basis).contiguous()
        if BASIS.renormalize:
            q, k = _l2norm(q), _l2norm(k)
        return q, k, key_dim**-0.5

    def decode(self, q, k, v, a, b, *, A_log, dt_bias, ssm_states, cache_indices, query_start_loc, **kwargs):
        q, k, scale = self._to_state_space(q, k)
        output = fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            scale=scale,
            use_qk_l2norm_in_kernel=False,
            softplus_beta=1.0,
            softplus_threshold=20.0,
        )
        return output.to(v.dtype)

    def extend(self, q, k, v, g, beta, *, ssm_states, cache_indices, query_start_loc, **kwargs):
        q, k, scale = self._to_state_space(q, k)
        # The chunked kernel only accepts keys and queries in the model's own dtype.
        return chunk_gated_delta_rule(
            q=q.to(v.dtype),
            k=k.to(v.dtype),
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            head_first=False,
            use_qk_l2norm_in_kernel=False,
        )

    def target_verify(self, *args, **kwargs):
        raise NotImplementedError("speculative decoding is not supported with a state basis")


def _with_subspace_kernel(init):
    """Route prompts and decoding through `SubspaceGDNKernel`."""

    @functools.wraps(init)
    def wrapped(self, model_runner):
        init(self, model_runner)
        kernels, kernel = self.kernel_dispatcher, SubspaceGDNKernel()
        kernels.decode_kernel = kernels.extend_kernel = kernels.verify_kernel = kernels.tree_verify_kernel = kernel
        kernels.supports_packed_decode = False
        # SGLang only warns when an external model package fails to import and then serves
        # the stock model, so the launch script looks for this line before benchmarking.
        logger.info(
            "Gated DeltaNet state basis active: %s, ranks %d-%d, stored key width %d, renormalize=%s",
            os.environ[BASIS_ENV],
            BASIS.ranks.min(),
            BASIS.ranks.max(),
            BASIS.width,
            BASIS.renormalize,
        )

    return wrapped


def _with_layer_basis(forward):
    """Make a backend entry point select the basis of the layer it was called for.

    The kernels are shared by all layers and are not told which layer they serve; the
    backend's `forward_decode` / `forward_extend` are, so they set it just before calling.
    """

    @functools.wraps(forward)
    def wrapped(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        self.kernel_dispatcher.decode_kernel.basis = _layer_basis(layer.layer_id, mixed_qkv.device)
        return forward(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)

    return wrapped


_dense_cache_params = Qwen3_5TextConfig.mamba2_cache_params.fget


def _compact_cache_params(config: Qwen3_5TextConfig):
    """State-pool layout with the key side of every recurrent state shrunk to the basis width."""
    params = _dense_cache_params(config)
    # The kernels store a state as [head, value, key].
    heads, value_dim, _ = params.shape.temporal
    compact = dataclasses.replace(params.shape, temporal=(heads, value_dim, BASIS.width))
    return dataclasses.replace(params, shape=compact)


GDNAttnBackend.__init__ = _with_subspace_kernel(GDNAttnBackend.__init__)
GDNAttnBackend.forward_decode = _with_layer_basis(GDNAttnBackend.forward_decode)
GDNAttnBackend.forward_extend = _with_layer_basis(GDNAttnBackend.forward_extend)
# `forward_extend` sets the basis for every layer, which SGLang's CUDA graphs for prompts would skip.
GDNAttnBackend._prefill_graph_extend_supported = lambda self: False
Qwen3_5TextConfig.mamba2_cache_params = property(_compact_cache_params)
