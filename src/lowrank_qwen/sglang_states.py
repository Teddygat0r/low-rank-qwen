"""What every SGLang plug-in with its own recurrent-state format has in common.

A plug-in describes its format as a `StateStore` and calls `install`. From then on, for every
Gated DeltaNet model (Qwen3.5, Qwen4 and relatives):

* decoding goes through `StateStore.decode`, one token per request and layer;
* prompts run through SGLang's stock kernel (Triton's, or FlashInfer's if the server is started with
  `--linear-attn-prefill-backend flashinfer`) on dense states that exist only during that
  forward pass (`PromptStates`), read with `StateStore.expand` and written back with
  `StateStore.compress`;
* `StateStore.before_decode` / `after_decode` run around every decode step, outside the
  recorded CUDA graph, for formats that tidy up their states every few tokens.

So two formats differ in nothing but the store, which is what makes them comparable. Importing
this module changes nothing. Not supported: prefix caching of recurrent states (start the
server with `--disable-radix-cache`).

With speculative decoding a step of the server runs several tokens per request and keeps only the
first ones (a *check*). A store that can do that has `StateStore.before_check`, `check` and `accept`.
SGLang then saves three vectors per token and, once it knows how many are accepted, applies those to
the states (`_reconstruct_ssm_from_tuples`); `accept` takes the place of this. SGLang itself takes
care of the short convolution in front of the states. Only for chains of guesses, not for trees.
"""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Callable

import torch
from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
from sglang.kernels.ops.attention.fla.fused_recurrent import fused_recurrent_gated_delta_rule_packed_decode
from sglang.kernels.ops.attention.fla.l2norm import gdn_prefill_qkv_prepare_fwd
from sglang.srt.layers.attention import hybrid_linear_attn_backend
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import FlashInferGDNKernel
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_parallel
from transformers import PretrainedConfig

logger = logging.getLogger(__name__)


class StateStore:
    """The recurrent states of all requests and layers, in some compact format.

    `pool` is SGLang's own state pool `[layers, slots, ...]`; SGLang hands each request one
    slot. `slots` arguments are `[requests]` indices into it.
    """

    def __init__(self, pool: torch.Tensor, key_heads: int):
        self.pool, self.key_heads = pool, key_heads

    def decode(self, layer: int, mixed, a, b, A_log, dt_bias, slots, out) -> None:
        """Run one token per request through layer `layer`, updating its states.

        `mixed` `[requests, (2 * key_heads * key_dim + heads * value_dim)]` holds queries, keys
        and values side by side; `a`, `b` `[requests, heads]` are the raw gate inputs, `A_log`,
        `dt_bias` `[heads]` the layer's parameters. A negative slot marks a padding request.
        The layer output goes to `out` `[requests, heads, value_dim]`.
        """
        raise NotImplementedError

    def expand(self, layers: slice, slots: torch.Tensor) -> torch.Tensor:
        """The dense float32 states `[layers, requests, heads, value_dim, key_dim]`."""
        raise NotImplementedError

    def compress(self, layers: slice, slots: torch.Tensor, dense: torch.Tensor) -> None:
        """Store the given dense states."""
        raise NotImplementedError

    def reset(self, slots: torch.Tensor) -> None:
        """New requests got these slots. SGLang has zeroed `pool`; anything kept elsewhere is stale."""

    def saw_prompt(self, layer: int, log_decay: torch.Tensor) -> None:
        """Called with the log forget gate `[1, tokens, heads]` of every prompt; for calibration."""

    # The number of the server's current pass, if every GPU has requests of its own (`--attn-dp-size`), else None. All GPUs run
    # every pass together, also those with nothing to do, so what they time by it happens on all of them at once.
    common_pass: int | None = None

    def before_decode(self) -> None:
        """Called before every decode step of the whole model."""

    def after_decode(self, slots: torch.Tensor) -> None:
        """Called after every decode step, with the slots that took part."""

    def after_prompt(self, requests: list[str]) -> None:
        """Called after every pass over prompts or parts of them, with the names of the requests."""

    def before_check(self, requests: list[str], slots: Callable[[], torch.Tensor]) -> None:
        """Called before every check of guessed tokens, with the requests that take part; `slots()` looks up theirs."""
        raise NotImplementedError("this state format does not support speculative decoding")

    def check(self, layer: int, mixed, a, b, A_log, dt_bias, slots, out) -> None:
        """Run the same number of tokens per request through layer `layer`. `accept` may take back the last ones.

        `mixed`, `a`, `b` and `out` have the tokens of the first request, then those of the second, and so on. The rest
        is as in `decode`.
        """
        raise NotImplementedError("this state format does not support speculative decoding")

    def accept(self, slots: torch.Tensor, last: torch.Tensor) -> None:
        """Of the last check keep tokens 0 to `last` `[requests]`, in all layers."""
        raise NotImplementedError("this state format does not support speculative decoding")


class DenseStore(StateStore):
    """SGLang's stock format and decode kernel."""

    def decode(self, layer, mixed, a, b, A_log, dt_bias, slots, out):
        # The kernel wants `[requests, 1, heads, value_dim]`; this is what `TritonGDNKernel.packed_decode` calls.
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=self.pool.shape[-1] ** -0.5,
            initial_state=self.pool[layer],
            out=out[:, None],
            ssm_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
        )

    def expand(self, layers, slots):
        return self.pool[layers, slots]

    def compress(self, layers, slots, dense):
        self.pool[layers, slots] = dense


class PromptStates:
    """Dense states of the prompts in one forward pass, expanded and compressed in groups of layers.

    Compressing one layer of one prompt is so little work that starting the GPU operations
    takes most of the time. Stacking the layers makes it one batch: 24 layers of one prompt
    take 0.3 ms instead of 7 ms (`scripts/step_speed.py`). The price is holding the dense
    states of a whole group at once, so groups shrink when many prompts run together.
    """

    MAX_GROUP_BYTES = 768 * 2**20  # all 24 layers for up to 16 prompts of Qwen3.5-4B

    def __init__(
        self, store: StateStore, slots: torch.Tensor, shape: tuple[int, int, int], tokens_before: list[int] | None
    ):
        """`shape`: `(heads, value_dim, key_dim)` of one layer's state of one request.

        `tokens_before`: how much of each prompt the server has read in earlier passes. New prompts start from zero
        without a look at the store. None if unknown.
        """
        self.store, self.slots, self.shape, self.layers = store, slots.long(), shape, len(store.pool)
        state_bytes = 4 * math.prod(shape)
        self.group_size = max(1, min(self.layers, self.MAX_GROUP_BYTES // (len(slots) * state_bytes)))
        self.group, self.dense = slice(0, 0), None
        self.all_continue = tokens_before is None or all(tokens_before)
        self.continuing = None  # which prompts have a state already, if some but not all do
        if not self.all_continue and any(tokens_before):
            assert len(tokens_before) == len(slots), (tokens_before, len(slots))
            places = torch.tensor([i for i, tokens in enumerate(tokens_before) if tokens]).pin_memory()
            self.continuing = places.to(slots.device, non_blocking=True)

    def _before(self) -> torch.Tensor:
        """The dense states `[layers, requests, heads, value_dim, key_dim]` of the group before this pass."""
        if self.all_continue:
            return self.store.expand(self.group, self.slots).contiguous()
        layers = self.group.stop - self.group.start
        dense = torch.zeros(layers, len(self.slots), *self.shape, device=self.slots.device)
        if self.continuing is not None:
            dense[:, self.continuing] = self.store.expand(self.group, self.slots[self.continuing])
        return dense

    def layer(self, index: int) -> torch.Tensor:
        """The dense states `[requests, heads, value_dim, key_dim]` of a layer, to be updated in place."""
        if self.dense is None:
            self.group = slice(index, min(index + self.group_size, self.layers))
            self.dense = self._before()
        return self.dense[index - self.group.start]

    def finish_layer(self, index: int) -> None:
        """Compress the group once its last layer is done."""
        if index + 1 == self.group.stop:
            self.store.compress(self.group, self.slots, self.dense)
            self.dense = None


def side_by_side(*parts: torch.Tensor) -> torch.Tensor:
    """`parts` `[tokens, heads, dim]` as one tensor `[tokens, all their numbers]`.

    SGLang cuts queries, keys and values out of such a tensor, so this puts them together again without a copy.
    """
    first, widths = parts[0], [x[0].numel() for x in parts]
    places = [(x.data_ptr() - first.data_ptr()) // x.element_size() for x in parts]
    rows = all(x.stride() == (sum(widths), x.shape[2], 1) for x in parts)
    if rows and places == [sum(widths[:i]) for i in range(len(parts))]:
        return first.as_strided((len(first), sum(widths)), (sum(widths), 1))
    return torch.cat([x.flatten(1) for x in parts], dim=1)


class StoreGDNKernel(TritonGDNKernel):
    """SGLang's Gated DeltaNet kernel interface on top of a `StateStore`."""

    supports_packed_decode = True

    store: StateStore
    prompt_states: PromptStates | None = None
    layer_index: int = 0  # set before every layer
    stock_kernel = None  # what SGLang had chosen for prompts

    def packed_decode(self, mixed_qkv, a, b, *, A_log, dt_bias, cache_indices, num_v_heads, head_v_dim, **kwargs):
        out = mixed_qkv.new_empty(1, len(mixed_qkv), num_v_heads, head_v_dim)
        self.store.decode(
            self.layer_index,
            mixed_qkv.contiguous(),
            a.contiguous(),
            b.contiguous(),
            A_log,
            dt_bias,
            cache_indices,
            out[0],
        )
        return out

    def decode(self, *args, **kwargs):
        raise NotImplementedError("decoding always takes the packed path")

    def extend(self, q, k, v, g, beta, *, ssm_states, cache_indices, query_start_loc, **kwargs):
        self.store.saw_prompt(self.layer_index, g)
        states = self.prompt_states.layer(self.layer_index)  # overwritten with the final states
        if isinstance(self.stock_kernel, FlashInferGDNKernel):
            # As in `FlashInferGDNKernel.extend`, which would copy the states out of a pool and back.
            q, k, v = gdn_prefill_qkv_prepare_fwd(q[0], k[0], v[0])
            output = self.stock_kernel._prefill_fn(
                q=q,
                k=k,
                v=v,
                g=g[0].float().exp(),
                beta=beta[0].float(),
                initial_state=states,
                output_state=states,
                output_final_state=True,
                cu_seqlens=query_start_loc.long(),
                output=None if kwargs.get("output") is None else kwargs["output"][0],
            )[0][None]
        else:
            output, _, _ = chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=states,
                initial_state_indices=torch.arange(len(states), device=states.device, dtype=cache_indices.dtype),
                cu_seqlens=query_start_loc,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
            )
        self.prompt_states.finish_layer(self.layer_index)
        # No per-chunk states are returned: there is nothing the backend could cache from them.
        return output, None, None

    def target_verify(
        self, A_log, dt_bias, q, k, v, a, b, *, cache_indices, query_start_loc, retrieve_parent_token, **kwargs
    ):
        assert retrieve_parent_token is None, "trees of guesses are not supported, only chains"
        slots, out = cache_indices[: len(query_start_loc) - 1], torch.empty(v.shape, dtype=v.dtype, device=v.device)
        gates = (x.reshape(v.shape[1:3]).contiguous() for x in (a, b))
        self.store.check(self.layer_index, side_by_side(q[0], k[0], v[0]), *gates, A_log, dt_bias, slots, out[0])
        return out


def install(
    name: str,
    make_store: Callable[[torch.Tensor, PretrainedConfig, list[int]], StateStore],
    backend: type = GDNAttnBackend,
    kernel_type: type = StoreGDNKernel,
) -> None:
    """Keep all Gated DeltaNet states of the model SGLang is about to load in `make_store(pool, config, layer_ids)`.

    `config` is the text model's configuration (`linear_num_key_heads` and so on), `layer_ids` are the numbers of the layers
    with states that this process holds. Other kinds of linear attention
    name their `backend` in SGLang and a `kernel_type` with the attributes of `StoreGDNKernel` (`sglang_kda.plugin`).
    """

    init, decode_layer, extend_layer = backend.__init__, backend.forward_decode, backend.forward_extend
    forward, clear_slots = ModelRunner._forward_raw, MambaPool.clear_slots
    stores = []  # the one that this server makes

    @functools.wraps(init)
    def backend_init(self, model_runner):
        init(self, model_runner)
        if hasattr(self.state_pool, "state_store"):
            return  # the head that guesses shares the pool of the model, but has no recurrent states of its own
        config, layer_ids = model_runner.model_config.hf_text_config, self.state_pool.mamba_layer_ids
        store = make_store(self.state_pool.mamba_cache.temporal, config, layer_ids)
        # Other kinds of pool clear their slots with a method of their own, which would skip `store.reset`.
        assert type(self.state_pool) is MambaPool, type(self.state_pool)
        self.state_pool.state_store = model_runner.state_store = store
        assert not stores, "two models with recurrent states"
        stores.append(store)
        kernels, kernel = self.kernel_dispatcher, kernel_type()
        kernel.stock_kernel = kernels.extend_kernel
        kernels.decode_kernel = kernels.extend_kernel = kernels.verify_kernel = kernels.tree_verify_kernel = kernel
        kernels.supports_packed_decode, kernel.store = True, store
        # SGLang only warns when an external model package fails to import and then serves the
        # stock model, so the launch script looks for this line before benchmarking.
        logger.info("Gated DeltaNet state format active: %s", name)

    @functools.wraps(decode_layer)
    def forward_decode(self, layer, forward_batch, *args, **kwargs):
        self.kernel_dispatcher.decode_kernel.layer_index = self.req_to_token_pool.mamba_map[layer.layer_id]
        return decode_layer(self, layer, forward_batch, *args, **kwargs)

    @functools.wraps(extend_layer)
    def forward_extend(self, layer, forward_batch, *args, **kwargs):
        if forward_batch.mamba_track_mask is not None:
            # SGLang would snapshot recurrent states for its prefix cache.
            raise NotImplementedError("custom state formats cannot be prefix-cached; start with --disable-radix-cache")
        kernel = self.kernel_dispatcher.extend_kernel  # also checks the guesses
        kernel.layer_index = self.req_to_token_pool.mamba_map[layer.layer_id]
        if kernel.layer_index == 0 and not forward_batch.forward_mode.is_target_verify():
            shape = layer.num_v_heads, layer.head_v_dim, layer.head_k_dim
            slots, tokens_before = self.forward_metadata.mamba_cache_indices, forward_batch.extend_prefix_lens_cpu
            kernel.prompt_states = PromptStates(kernel.store, slots, shape, tokens_before)
        return extend_layer(self, layer, forward_batch, *args, **kwargs)

    def prewarm_flashinfer(self, model):
        """SGLang compiles FlashInfer's kernels when it starts, but only if it finds that kernel in its place."""
        kernels = self.kernel_dispatcher
        ours = kernels.extend_kernel
        kernels.extend_kernel = getattr(ours, "stock_kernel", ours)  # the head that guesses has no kernel of ours
        prewarm(self, model)
        kernels.extend_kernel = ours

    @functools.wraps(forward)
    def forward_raw(self, forward_batch, *args, **kwargs):
        mode, store = forward_batch.forward_mode, getattr(self, "state_store", None)
        if store is None or mode.is_idle():  # the head that guesses is a model of its own, without recurrent states
            return forward(self, forward_batch, *args, **kwargs)
        store.common_pass = self.forward_pass_id if get_parallel().attn_dp_size > 1 else None
        if mode.is_decode():
            store.before_decode()
        elif mode.is_target_verify():
            slots_of = self.req_to_token_pool.get_mamba_indices
            store.before_check(forward_batch.rids, lambda: slots_of(forward_batch.req_pool_indices))
        output = forward(self, forward_batch, *args, **kwargs)
        if mode.is_decode():
            store.after_decode(self.req_to_token_pool.get_mamba_indices(forward_batch.req_pool_indices))
        elif not mode.is_target_verify():
            store.after_prompt(forward_batch.rids)
        return output

    def accept_tokens(ssm_states, u, k, g, slots, rows, last_accepted, dest_indices=None, **kwargs):
        (store,) = stores
        assert ssm_states is store.pool and dest_indices is None
        store.accept(slots, last_accepted)

    @functools.wraps(clear_slots)
    def clear_and_reset(self, slots):
        clear_slots(self, slots)
        if hasattr(self, "state_store"):  # not while SGLang sets itself up
            self.state_store.reset(slots)

    # `PromptStates` works on groups of layers, which cannot be recorded into SGLang's CUDA graphs for prompts.
    backend._prefill_graph_extend_supported = lambda self: False
    backend.__init__, backend.forward_decode, backend.forward_extend = backend_init, forward_decode, forward_extend
    if backend is GDNAttnBackend:
        prewarm, backend.prewarm_flashinfer_extend = backend.prewarm_flashinfer_extend, prewarm_flashinfer
    ModelRunner._forward_raw, MambaPool.clear_slots = forward_raw, clear_and_reset
    assert hasattr(hybrid_linear_attn_backend, "_reconstruct_ssm_from_tuples"), "another version of SGLang"
    hybrid_linear_attn_backend._reconstruct_ssm_from_tuples = accept_tokens
