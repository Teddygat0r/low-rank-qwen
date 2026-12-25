"""SinkState and FastRebase: low-rank states that buffer recent tokens and tidy up every few steps.

Rebuilt from the papers, which released no code. Both keep the same kind of state (see
`kernels`) and differ in how the buffer is folded in and in how ranks are chosen:

* **SinkState** (arXiv 2611.14246): every 8 tokens an exact SVD of the 8 strongest directions and
  the 8 buffered tokens; the result is merged with the other directions, and whatever falls
  below `epsilon` times the largest singular value is dropped, so the rank of each state moves
  on its own. A different eighth of the layers does this at each step.
* **FastRebase** (arXiv 2612.28739): every 16 tokens the oldest 16 of 20 buffered tokens are folded
  in by one step of subspace iteration, at a rank fixed per head beforehand (`spectra`).

Where this departs from the papers:

* Slots have a fixed size, that of a dense state, instead of being packed to each state's rank.
  Speed does not depend on it, since only used rows are read; memory is reported as if packed.
* SinkState's helper that merges leftover directions on the CPU is missing. In the paper it
  lowers ranks by 1.2 to 1.75 times; `epsilon` alone decides them here.
* Prompts run on dense states that are compressed at the end, like for every method here.
"""

from __future__ import annotations

import logging

import torch

from lowrank_qwen import adaptive
from lowrank_qwen.sglang_adaptive.kernels import gram_schmidt
from lowrank_qwen.sglang_baselines import kernels
from lowrank_qwen.sglang_states import StateStore

logger = logging.getLogger(__name__)

DENSE = -1  # in place of a rank: the slot holds a dense state


class BufferedStore(StateStore):
    """Core rows (or a dense state) in SGLang's pool, the buffer of recent tokens next to it.

    `period` is the number of tokens between two clean-ups of a layer and `carried` the number of
    buffered tokens a clean-up leaves in place. All requests share one schedule; the buffer of
    a request that joined halfway simply starts with empty rows (weight 0).
    """

    period: int
    carried: int = 0

    def __init__(self, pool: torch.Tensor, key_heads: int):
        super().__init__(pool, key_heads)
        layers, slots, heads, value_dim, key_dim = pool.shape
        assert value_dim == key_dim, "a dense state must fill the same space as max_rank rows"
        self.value_dim, self.row, self.max_rank = value_dim, value_dim + key_dim, key_dim // 2
        states, rows = (layers, slots, heads), self.period + self.carried
        self.buffer = pool.new_zeros(*states, rows, self.row)
        self.weights = pool.new_zeros(*states, rows, dtype=torch.float32)
        self.core_decay = pool.new_ones(states, dtype=torch.float32)
        self.ranks = torch.zeros(states, dtype=torch.int32, device=pool.device)
        self.steps = 0
        # The buffer row each layer writes at each step of the period.
        step, layer = torch.arange(self.period)[:, None], torch.arange(layers)[None, :]
        self.schedule = (self.carried + self.phase(step, layer)).int().to(pool.device)
        self.position = self.schedule[0].clone()  # read by the kernels, also inside a CUDA graph
        self.due = [
            torch.nonzero(row == rows - 1).flatten().to(pool.device)
            for row in self.carried + self.phase(step, layer).expand(-1, layers)
        ]

    def phase(self, step: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
        """How far each layer is into its period."""
        return (step + 0 * layer) % self.period

    @property
    def states(self):
        return self.pool, self.buffer, self.weights, self.core_decay, self.ranks

    def reset(self, slots):
        self.weights[:, slots] = 0
        self.core_decay[:, slots] = 1

    def decode(self, layer, mixed, a, b, A_log, dt_bias, slots, out):
        states = (tensor[layer] for tensor in self.states)
        kernels.append_step(
            mixed, a, b, A_log, dt_bias, out, *states, self.position[layer : layer + 1], slots, self.key_heads
        )

    def before_decode(self):
        self.position.copy_(self.schedule[self.steps % self.period])

    def after_decode(self, slots):
        layers = self.due[self.steps % self.period]
        self.steps += 1
        if len(layers):
            self.clean_up(layers, slots)

    def clean_up(self, layers: torch.Tensor, slots: torch.Tensor) -> None:
        raise NotImplementedError

    def pairs(self, layers: torch.Tensor) -> torch.Tensor:
        """`layer * heads + head` for every head of the given layers."""
        heads = torch.arange(self.pool.shape[2], device=layers.device)
        return (layers[:, None] * len(heads) + heads).flatten()

    def expand(self, layers, slots):
        core, buffer, weights, decay, ranks = (tensor[layers, slots] for tensor in self.states)
        core, buffer = core.float(), buffer.float()
        rows = core.reshape(*core.shape[:-2], self.max_rank, self.row)
        used = torch.arange(self.max_rank, device=core.device) < ranks[..., None]
        low_rank = (rows[..., : self.value_dim] * used[..., None]).mT @ rows[..., self.value_dim :]
        dense = torch.where((ranks == DENSE)[..., None, None], core, low_rank) * decay[..., None, None]
        return dense + (buffer[..., : self.value_dim] * weights[..., None]).mT @ buffer[..., self.value_dim :]

    def compress(self, layers, slots, dense):
        """Also returns the singular values of the stored rows, strongest first."""
        # `adaptive.factor` alone multiplies by the state twice between orthonormalisations, which
        # squares the gaps between directions: those near 1% of the strongest, which SinkState's
        # threshold is about, could drown in rounding. So clean up after every multiplication.
        left, right = adaptive.factor(dense, self.max_rank, iterations=0, orthonormal=gram_schmidt)
        for _ in range(2):
            right = gram_schmidt(dense.mT @ gram_schmidt(left))
            left = dense @ right
        rows, sigma = kernels.svd_rows(left, right)
        ranks = self.choose_ranks(layers, sigma)
        rows = self.to_core(rows, sigma)
        keep_dense = (ranks == DENSE)[..., None, None]
        self.pool[layers, slots] = torch.where(keep_dense, dense, rows.reshape(dense.shape)).to(self.pool.dtype)
        self.ranks[layers, slots] = ranks
        self.weights[layers, slots] = 0
        self.core_decay[layers, slots] = 1
        return sigma

    def choose_ranks(self, layers: slice, sigma: torch.Tensor) -> torch.Tensor:
        """Ranks `[layers, requests, heads]` for states with singular values `sigma`; `DENSE` to not compress."""
        raise NotImplementedError

    def to_core(self, rows: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Core rows for the directions `rows` (`sigma * u | v`, strongest first)."""
        return rows


class SinkStateStore(BufferedStore):
    """Core rows are `sigma * u | v`, strongest first."""

    period = 8
    LOG_EVERY = 256  # decode steps

    def __init__(self, pool, key_heads, epsilon: float = 1e-2, period: int = 8):
        self.epsilon = epsilon  # the paper's threshold for Qwen models
        self.period = period  # 8 in the paper
        super().__init__(pool, key_heads)
        self.sigmas = pool.new_zeros(*pool.shape[:3], self.max_rank, dtype=torch.float32)  # of the core rows

    def phase(self, step, layer):
        return (step + layer) % self.period

    def compress(self, layers, slots, dense):
        self.sigmas[layers, slots] = super().compress(layers, slots, dense)

    def clean_up(self, layers, slots):
        pairs = self.pairs(layers)
        # As many of the strongest directions as buffered tokens, like the paper: the SVD needs a power of two.
        kernels.local_svd(self.states, self.sigmas, pairs, slots, self.epsilon, active=self.period)
        kernels.fold_dense(self.states, pairs, slots)
        if self.steps % self.LOG_EVERY == 0:
            ranks = self.ranks[:, slots].float()
            logger.info(
                "SinkState after %d steps, %d requests: mean rank %.1f, %.1f%% at the cap of %d, %.1f%% dense",
                self.steps,
                len(slots),
                ranks[ranks >= 0].mean(),
                100 * (ranks == self.max_rank).float().mean(),
                self.max_rank,
                100 * (ranks == DENSE).float().mean(),
            )

    def choose_ranks(self, layers, sigma):
        ranks = ((sigma >= self.epsilon * sigma[..., :1]) & (sigma > 0)).sum(-1).int()
        # All 64 directions needed: probably more are, so the low-rank form would save nothing.
        return torch.where(ranks == self.max_rank, DENSE, ranks)


class FastRebaseStore(BufferedStore):
    """Core rows are `w | u` with orthonormal `w`: the value side is the basis that follows the request."""

    period, carried = 16, 4

    def __init__(self, pool, key_heads, head_ranks: torch.Tensor):
        """`head_ranks` `[layers, heads]` from `spectra.calibrated_ranks`; 0 keeps a head dense."""
        super().__init__(pool, key_heads)
        assert head_ranks.shape == (pool.shape[0], pool.shape[2]), (head_ranks.shape, pool.shape)
        self.head_ranks = torch.where(head_ranks > 0, head_ranks, DENSE).int().to(pool.device)
        self.ranks[:] = self.head_ranks[:, None]
        flat = self.head_ranks.flatten()
        self.low_rank_heads = torch.nonzero(flat != DENSE).flatten()
        self.dense_heads = torch.nonzero(flat == DENSE).flatten()

    def clean_up(self, layers, slots):  # all layers at once
        kernels.rebase(self.states, self.low_rank_heads, slots)
        kernels.fold_dense(self.states, self.dense_heads, slots)

    def choose_ranks(self, layers, sigma):
        return self.head_ranks[layers][:, None].expand(sigma.shape[:-1])

    def to_core(self, rows, sigma):
        left, right = rows[..., : self.value_dim], rows[..., self.value_dim :]
        # The basis must be complete even where the state is empty: the update can only turn
        # stored directions towards new ones, so an all-zero direction would stay zero forever.
        # The paper starts from a random basis for the same reason.
        empty = (sigma <= 1e-5 * sigma[..., :1])[..., None]
        random = torch.randn(left.shape[-2:], generator=torch.Generator().manual_seed(0)).to(left)
        basis = torch.where(empty, random, left / sigma[..., None].clamp_min(1e-30))
        basis = gram_schmidt(basis.mT.contiguous()).mT
        coefficients = torch.where(empty, 0, right * sigma[..., None])
        return torch.cat([basis, coefficients], dim=-1)
