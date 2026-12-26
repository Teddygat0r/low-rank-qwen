"""Kimi Delta Attention (KDA) on dense states and on buffered low-rank states: the reference in plain PyTorch.

KDA (Kimi Linear, arXiv 2510.26692, Eq. 1) is Gated DeltaNet with a finer forget gate: one number per head
*and key coordinate* instead of one per head. With states `S` `[..., value_dim, key_dim]`, one token does

    S <- S * decay            (column by column: `decay` is `[..., key_dim]`)
    write = beta (value - S key)
    S <- S + write key^T
    output = S query

A token still adds a single direction, so a state can be kept as `left right^T` plus a buffer of
the last tokens, as in `sglang_adaptive.delayed`. But forgetting now rescales every coordinate of all
keys stored so far by a factor of its own. Rewriting the stored keys at every token would cost what the
buffer saves. `Buffered` therefore keeps the product `D` of all gates since the last fold, once per head
(`key_dim` numbers), and stores the key of token j divided by `D_j`:

    S_t = left (D_t right)^T + sum_j write_j (D_t key_j / D_j)^T

`D_t` is a common factor of everything that is stored, so it can be moved to the reader: a token multiplies its
own query and key by `D_t` and then reads stored rows and buffer alike, without a weight per row. The
fold multiplies the rows by `D_t` once, and `D` starts again at 1.

`D` must not leave the range of the numbers. See `bounded`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import torch

LARGEST_LOG = {torch.float32: 80.0, torch.float64: 350.0}
"""`exp` of plus or minus this is an ordinary number (bfloat16 has the range of float32). In float64 its square is one, too, for `run`."""


def bounded(log_decay: torch.Tensor, tokens: int) -> torch.Tensor:
    """The log gates, cut off from below so that the product of `tokens` of them and its inverse stay in range.

    For 8 tokens in float32 the bound is -10: a channel that wants to forget everything keeps
    a share of `exp(-10)` = 5e-5 of its old content, far below what bfloat16 resolves (4e-3). Bounding the
    product instead would be wrong: a channel at the bound could not forget what came later. Kimi K3
    never goes below -5, so up to 16 tokens nothing changes for it.
    """
    return log_decay.clamp_min(-LARGEST_LOG[log_decay.dtype] / tokens)


def dense_step(state, query, key, value, log_decay, beta):
    """One token on dense states. `query` (scaled) and `key` are normalised, `log_decay` is `[..., key_dim]`.

    Returns the layer output `[..., value_dim]` and the new states.
    """
    state = state * log_decay.exp()[..., None, :]
    write = beta[..., None] * (value - (state @ key[..., None])[..., 0])
    state = state + write[..., None] * key[..., None, :]
    return (state @ query[..., None])[..., 0], state


@dataclasses.dataclass(frozen=True)
class Buffered:
    """The states `left (decay * right)^T`: some columns from the last fold, then one per token since."""

    left: torch.Tensor
    """`[..., value_dim, columns]`"""
    right: torch.Tensor
    """`[..., key_dim, columns]`"""
    decay: torch.Tensor
    """`[..., key_dim]`: the product of all gates since the last fold."""

    @classmethod
    def of(cls, left: torch.Tensor, right: torch.Tensor) -> Buffered:
        """Just folded: nothing has been forgotten since."""
        return cls(left, right, right.new_ones(right.shape[:-1]))

    def expand(self) -> torch.Tensor:
        """The dense states `[..., value_dim, key_dim]`."""
        return self.left @ (self.decay[..., None] * self.right).mT


def step(state: Buffered, query, key, value, log_decay, beta) -> tuple[torch.Tensor, Buffered]:
    """`dense_step` on buffered states: the same output, and one more column. The gates must be `bounded`."""
    decay = state.decay * log_decay.exp()

    def read(x):  # the old state, after this token's forgetting, times x
        return (state.left @ (state.right.mT @ (decay * x)[..., None]))[..., 0]

    write = beta[..., None] * (value - read(key))
    output = read(query) + write * (key * query).sum(-1, keepdim=True)
    left = torch.cat([state.left, write[..., None]], dim=-1)
    right = torch.cat([state.right, (key / decay)[..., None]], dim=-1)
    return output, Buffered(left, right, decay)


def fold(state: Buffered, rank: int) -> Buffered:
    """The best approximation of the states with `rank` columns; exact if that is `key_dim` or more."""
    basis, coordinates = torch.linalg.qr(state.decay[..., None] * state.right)
    vectors, sizes, directions = torch.linalg.svd(state.left @ coordinates.mT, full_matrices=False)
    left = (vectors * sizes[..., None, :])[..., :rank]
    return Buffered.of(left, (basis @ directions.mT)[..., :rank])


def run(query, key, value, log_decay, beta, state=None, chunk: int = 16, after_chunk: Callable | None = None):
    """A whole text on dense states: the outputs `[..., tokens, value_dim]` and the last states.

    `query`, `key`, `log_decay` `[..., tokens, key_dim]`, `value` `[..., tokens, value_dim]`, `beta` `[..., tokens]`.
    Computes in float64, `chunk` tokens at once: within a chunk the writes solve a triangular system. This
    is `Buffered` written as matrices, and it can be differentiated.

    `after_chunk(tokens so far, states)` may return changed states, for example cut back to a rank.
    """
    query, key, value, log_decay, beta = (x.double() for x in (query, key, value, log_decay, beta))
    if state is None:
        state = value.new_zeros(*value.shape[:-2], value.shape[-1], key.shape[-1])
    outputs, state, tokens = [], state.double(), query.shape[-2]
    for start in range(0, tokens, chunk):
        now = slice(start, min(start + chunk, tokens))
        total = bounded(log_decay[..., now, :], chunk).cumsum(-2)
        # Not `key / decay`: the derivative of that divides by the square of `decay`.
        decay, stored_key = total.exp(), key[..., now, :] * (-total).exp()
        k = key[..., now, :] * decay
        q, b = query[..., now, :] * decay, beta[..., now, None]
        # (1 + beta * overlap) write = beta (value - old state * key)
        overlap = b * (k @ stored_key.mT).tril(-1)
        wanted = b * (value[..., now, :] - k @ state.mT)
        write = torch.linalg.solve_triangular(
            overlap + torch.eye(overlap.shape[-1]).to(overlap), wanted, upper=False, unitriangular=True
        )
        outputs.append(q @ state.mT + (q @ stored_key.mT).tril() @ write)
        state = (state + write.mT @ stored_key) * decay[..., -1:, :]
        if after_chunk is not None:
            changed = after_chunk(now.stop, state)
            state = state if changed is None else changed
    return torch.cat(outputs, dim=-2), state
