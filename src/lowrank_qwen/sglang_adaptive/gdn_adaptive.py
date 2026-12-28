"""SGLang plug-in: Gated DeltaNet recurrent states kept as per-request low-rank factors.

Start the server with

    SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_adaptive
    LOWRANK_QWEN_ADAPTIVE=adaptive-r16-greedy
    ... --disable-radix-cache

SGLang imports every module of its "external model package" in the process that owns the
model, before the model and its memory pools are built. Importing this module changes two
things for Qwen3.5 and Qwen4 (the model weights and everything else stay stock; `lowrank_qwen.sglang_states`
does the wiring):

* Each request's recurrent-state slot shrinks from `[heads, value_dim, key_dim]` to the two
  factors of `lowrank_qwen.adaptive`, stacked as `[heads, value_dim + key_dim, columns]`, in
  float32 or (configurations named `...-bf16`) bfloat16.
* Decoding updates the factors directly (`adaptive.step`), one token per request and step;
  every rule but `svd` runs as one fused kernel (`kernels.step`). A prompt is
  processed by the stock kernel on dense states that exist only during that forward pass; the
  results are compressed once, many layers in one call.

Uneven ranks (`adaptive-u16[-bf16]`, see `lowrank_qwen.uneven`) use the same pool, but its
heads and columns lose their meaning: a slot is one stretch of memory per layer, and
`UnevenStore` knows where in it each state lies. They need the costs that
`lowrank_qwen.calibrate` measures, in the file named by `LOWRANK_QWEN_RANKS` (`uneven.cost_file`).

Otherwise no calibration and no basis file are needed. Not supported: prefix caching of
recurrent states (hence `--disable-radix-cache`). The `svd` rule calls a solver, which cannot be
recorded into a CUDA graph: add `--disable-decode-cuda-graph --disable-prefill-cuda-graph` for it.
`python -m lowrank_qwen.serve` sets all of this.

Speculative decoding (`--speculative-algorithm NEXTN --speculative-eagle-topk 1`, in our scripts `-mtp3` after the name
of the configuration) works with states that are cut back every few tokens (`guessing.py`); int8 needs the CUDA kernels.
"""

from __future__ import annotations

import dataclasses
import logging
import os

import torch
import torch.nn.functional as F
from sglang.srt.configs.qwen3_next import Qwen3NextConfig  # what Qwen3.5 and Qwen4 inherit the state layout from
from sglang.srt.runtime_context import get_spec

# The reference model's own normalisation, which is also what the stock kernels compute.
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

from lowrank_qwen import adaptive, sglang_states, uneven
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.sglang_adaptive import cuda, kernels
from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW, DelayedStore
from lowrank_qwen.sglang_adaptive.guessing import GuessingStore

CONFIG_ENV = "LOWRANK_QWEN_ADAPTIVE"
RANKS_ENV = "LOWRANK_QWEN_RANKS"

CONFIG = AdaptiveState.parse(os.environ.get(CONFIG_ENV, ""))
if CONFIG is None:
    raise RuntimeError(f"{__name__} was loaded but {CONFIG_ENV} does not name an adaptive configuration")


def split(slots: torch.Tensor, value_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The `left` and `right` factors stored in state slots `[..., value_dim + key_dim, rank]`."""
    return slots[..., :value_dim, :], slots[..., value_dim:, :]


def join(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """State slots holding the given factors; the inverse of `split`."""
    return torch.cat([left, right], dim=-2)


class AdaptiveStore(sglang_states.StateStore):
    """States as the two factors of `lowrank_qwen.adaptive`; the pool is `[layers, slots, heads, value_dim + key_dim, columns]`.

    The rank is the number of columns, or one less (see `AdaptiveState.columns`).
    """

    def __init__(self, pool: torch.Tensor, key_heads: int, value_dim: int, rule: str, rank: int | None = None):
        super().__init__(pool, key_heads)
        self.value_dim, self.rule = value_dim, rule
        columns = pool.shape[-1]
        self.rank = rank or columns
        assert self.rank in (columns, columns - 1), f"no kernel for rank {rank} in {columns} columns"
        repairs = adaptive.AdaptiveState(self.rank, rule, pool.dtype).repairs_in_turn
        self.turn = torch.zeros(1, dtype=torch.int32, device=pool.device) if repairs else None

    def before_decode(self):
        if self.turn is not None:
            self.turn += 1

    def decode(self, layer, mixed, a, b, A_log, dt_bias, slots, out):
        states = self.pool[layer]
        if self.rule != "svd":
            spare = self.rank < states.shape[-1]
            kernels.step(mixed, a, b, A_log, dt_bias, states, slots, out, self.key_heads, self.rule, self.turn, spare)
            return

        # The svd rule calls a solver, so it runs as separate PyTorch operations.
        heads, value_dim, key_dim = states.shape[1], self.value_dim, states.shape[2] - self.value_dim
        qk = self.key_heads * key_dim
        q, k, v = mixed.float().split([qk, qk, heads * value_dim], dim=-1)

        def per_value_head(x):  # each key head serves several value heads, and every value head has its own state
            return l2norm(x.view(-1, self.key_heads, key_dim)).repeat_interleave(heads // self.key_heads, dim=1)

        decay = torch.exp(-A_log.float().exp() * F.softplus(a.float() + dt_bias.float()))
        # Padding requests of a fixed-size batch carry slot -1; SGLang reserves slot 0 for them.
        slots = slots.long().clamp_min(0)
        left, right = split(states[slots].float(), value_dim)
        output, left, right = adaptive.step(
            left,
            right,
            per_value_head(q) * key_dim**-0.5,
            per_value_head(k),
            v.view(-1, heads, value_dim),
            decay,
            b.float().sigmoid(),
            self.rule,
        )
        states[slots] = self._stored(join(left, right))
        out.copy_(output)

    def _stored(self, factors: torch.Tensor) -> torch.Tensor:
        factors = F.pad(factors, (0, self.pool.shape[-1] - factors.shape[-1]))
        return adaptive.round_factors(factors, self.pool.dtype).to(self.pool.dtype)

    def expand(self, layers, slots):
        return adaptive.expand(*split(self.pool[layers, slots].float(), self.value_dim))

    def compress(self, layers, slots, dense):
        factors = adaptive.factor(dense, self.rank, orthonormal=kernels.gram_schmidt)
        self.pool[layers, slots] = self._stored(join(*factors))


class UnevenStore(sglang_states.StateStore):
    """States with a rank of their own, or dense (`lowrank_qwen.uneven`); all in the pool `[layers, slots, ...]`.

    `columns` `[layers, heads]` says how much each state gets. `weakest` is the only rule.
    """

    def __init__(self, pool: torch.Tensor, key_heads: int, value_dim: int, key_dim: int, columns: torch.Tensor):
        super().__init__(pool, key_heads)
        # `step_group` takes a dense state for as large as `uneven.DENSE` columns.
        assert value_dim * key_dim == uneven.DENSE * (value_dim + key_dim) and value_dim == key_dim
        self.value_dim, self.key_dim, self.columns = value_dim, key_dim, columns.cpu()
        layers, slots = pool.shape[:2]
        self.slot_size = pool[0, 0].numel()
        column = value_dim + key_dim
        places = uneven.places(self.columns, self.slot_size // column)
        # The first number of every state in slot 0. `uneven.places` starts each at a multiple of its own size.
        self.offsets = (places[..., 0] * slots * self.slot_size + places[..., 1] * column).to(pool.device)
        self.groups = [
            [
                kernels.GroupPlaces(
                    g.columns,
                    g.heads.to(pool.device, torch.int32),
                    self.offsets[layer][g.heads.to(pool.device)] // (g.columns * column),
                    self.slot_size,
                )
                for g in uneven.groups(self.columns[layer])
            ]
            for layer in range(layers)
        ]
        repairs = AdaptiveState(1, "weakest", pool.dtype).repairs_in_turn
        self.turn = torch.zeros(1, dtype=torch.int32, device=pool.device) if repairs else None

    def before_decode(self):
        if self.turn is not None:
            self.turn += 1

    def decode(self, layer, mixed, a, b, A_log, dt_bias, slots, out):
        for group in self.groups[layer]:
            kernels.step_group(mixed, a, b, A_log, dt_bias, self.pool, slots, out, self.key_heads, group, self.turn)

    def _members(self, layers: slice, slots: torch.Tensor):
        """For every size of state in `layers`: the size, which states have it, and where all their numbers are.

        The states are given by layer (from the start of `layers`) and head, both `[states]`; the
        numbers by their index in the whole pool, `[states, requests, numbers of a state]`.
        """
        columns = self.columns[layers]
        for size in columns.unique().tolist():
            layer, head = (x.to(self.pool.device) for x in (columns == size).nonzero(as_tuple=True))
            start = self.offsets[layers][layer, head][:, None] + slots.long() * self.slot_size
            count = size * (self.value_dim + self.key_dim)
            yield size, layer, head, start[..., None] + torch.arange(count, device=start.device)

    def expand(self, layers, slots):
        shape = (*self.columns[layers].shape, len(slots), self.value_dim, self.key_dim)
        dense = torch.empty(shape, device=self.pool.device)  # [layers, heads, requests, ...] while it is filled
        for size, layer, head, numbers in self._members(layers, slots):
            states = self.pool.view(-1)[numbers].float()
            if size == uneven.DENSE:
                states = states.view(*states.shape[:2], self.value_dim, self.key_dim)
            else:
                factors = states.view(*states.shape[:2], self.value_dim + self.key_dim, size)
                states = adaptive.expand(*split(factors, self.value_dim))
            dense[layer, head] = states
        return dense.transpose(1, 2)

    def compress(self, layers, slots, dense):
        dense = dense.transpose(1, 2)
        for size, layer, head, numbers in self._members(layers, slots):
            states = dense[layer, head]
            if size != uneven.DENSE:
                states = join(*adaptive.factor(states, size, orthonormal=kernels.gram_schmidt))
            rounded = adaptive.round_factors(states.float(), self.pool.dtype).to(self.pool.dtype)
            self.pool.view(-1)[numbers] = rounded.reshape(numbers.shape)


_dense_cache_params = Qwen3NextConfig.mamba2_cache_params.fget


def _factored_cache_params(config: Qwen3NextConfig):
    """State-pool layout holding both factors of every recurrent state."""
    params = _dense_cache_params(config)
    heads, value_dim, key_dim = params.shape.temporal  # the kernels store a state as [head, value, key]
    int8 = CONFIG.dtype == torch.int8  # packed into bfloat16 numbers
    row = INT8_ROW if int8 else value_dim + key_dim
    factored = dataclasses.replace(params.shape, temporal=(heads, row, CONFIG.columns))
    dtype = dataclasses.replace(params.dtype, temporal=torch.bfloat16 if int8 else CONFIG.dtype)
    return dataclasses.replace(params, shape=factored, dtype=dtype)


def _make_store(pool: torch.Tensor, config: Qwen3NextConfig, layer_ids: list[int]) -> sglang_states.StateStore:
    shape = (len(pool), config.linear_num_value_heads)
    sizes = (config.linear_num_key_heads, config.linear_value_head_dim, config.linear_key_head_dim)
    if CONFIG.uneven:
        columns = uneven.load_columns(os.environ[RANKS_ENV], CONFIG.rank, *shape, CONFIG.period, CONFIG.rank_16)
    else:
        columns = torch.full(shape, CONFIG.rank)
    if CONFIG.period > 1:
        logging.getLogger(__name__).info("Kernels in plain CUDA: %s", ", ".join(sorted(cuda.ENABLED)) or "none")
        delayed = (pool, *sizes, columns, CONFIG.period, CONFIG.rule, CONFIG.dtype == torch.int8)
        if tokens := get_spec().speculative_num_draft_tokens:  # what it guesses, and the token before
            logging.getLogger(__name__).info("Checks of %d tokens per request", tokens)
            return GuessingStore(*delayed, tokens=tokens)
        return DelayedStore(*delayed)
    if CONFIG.uneven:
        return UnevenStore(pool, *sizes, columns)
    return AdaptiveStore(pool, config.linear_num_key_heads, config.linear_value_head_dim, CONFIG.rule, CONFIG.rank)


Qwen3NextConfig.mamba2_cache_params = property(_factored_cache_params)
sglang_states.install(CONFIG.name, _make_store)
