"""Recurrent states kept low-rank per request, in a basis that follows the request.

A dense Gated DeltaNet state `S` (`[value_dim, key_dim]`) is stored as two thin factors,
`S = left @ right.T` with `left` `[value_dim, rank]` and `right` `[key_dim, rank]`. Unlike a
fixed basis (`subspace.py`), `right` belongs to one request and changes as it runs.

Reading the state and applying one token's write are exact on the factors; the write adds
one direction, so afterwards the state is brought back to `rank` directions. `RULES` holds
the ways to do that:

* `svd`: drop the weakest direction of the new state (its best rank-`rank` approximation),
  which takes a small decomposition per head and token.
* `greedy`: overwrite the weakest stored column if the new direction is stronger. No
  decomposition at all, but a column is only as weak as the basis makes it look: the stored
  columns are old key directions, not the state's own strongest directions.
* `rotate`: `greedy` after one round of pairwise rotations (`_rotate_pairs`). Over a few
  tokens the rounds add up to an SVD of the state, so the weakest column approaches the
  weakest direction, still without calling a solver.

Invariant: the columns of `right` are orthonormal, or zero where a slot is empty (then the
matching `left` column is zero too). That makes the energy of the state the sum of the
squared entries of `left`, which is what all rules rank directions by.

Pure PyTorch on tensors with any leading dimensions; used by the PyTorch reference
(`hf_reference`) and by the SGLang plug-in (`sglang_adaptive`).
"""

from __future__ import annotations

import dataclasses
import functools
import re

import torch


def negligible(x: torch.Tensor) -> float:
    """Share of the strongest direction's energy below which a direction counts as empty.

    It is the rounding precision of a Gram matrix in the dtype of `x` (about 1e-6 in float32),
    so nothing measurable is lost.
    """
    return 10 * torch.finfo(x.dtype).eps


@dataclasses.dataclass(frozen=True)
class AdaptiveState:
    """A per-request low-rank state configuration, named like `adaptive-r16-greedy`."""

    rank: int
    rule: str

    def __post_init__(self):
        if self.rule not in RULES:
            raise ValueError(f"unknown rule {self.rule!r}, expected one of {sorted(RULES)}")

    @classmethod
    def parse(cls, name: str) -> AdaptiveState | None:
        """The configuration called `name`, or None if `name` is not an adaptive configuration."""
        match = re.fullmatch(r"adaptive-r(\d+)-(\w+)", name)
        return cls(int(match[1]), match[2]) if match else None

    @property
    def name(self) -> str:
        return f"adaptive-r{self.rank}-{self.rule}"

    def state_bytes(self, layers: int, heads: int, value_dim: int, key_dim: int) -> int:
        """Bytes of float32 recurrent state per request: both factors of every head."""
        return layers * heads * (value_dim + key_dim) * self.rank * 4


def empty(batch_shape: tuple[int, ...], value_dim: int, key_dim: int, rank: int, device=None):
    """Factors of all-zero states."""
    return (
        torch.zeros(*batch_shape, value_dim, rank, device=device),
        torch.zeros(*batch_shape, key_dim, rank, device=device),
    )


def expand(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """The dense states `[..., value_dim, key_dim]` that the factors stand for."""
    return left @ right.mT


@functools.cache
def _probe(rows: int, columns: int, device: torch.device) -> torch.Tensor:
    """A fixed random test matrix, so that `factor` is deterministic."""
    return torch.randn(rows, columns, generator=torch.Generator().manual_seed(0)).to(device)


def _orthonormal(columns: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt: an orthonormal basis of the column space of `[..., n, m]`, column by column.

    A column that adds (numerically) nothing to the ones before it becomes zero, so the result
    obeys the invariant on `right` whatever the rank of the input.
    """
    basis = torch.zeros_like(columns)
    for j in range(columns.shape[-1]):
        column = columns[..., j]
        original_length = column.norm(dim=-1, keepdim=True)
        for _ in range(2):  # the second pass removes what rounding left behind
            column = column - (basis @ (basis.mT @ column[..., None]))[..., 0]
        length = column.norm(dim=-1, keepdim=True)
        fresh = length > negligible(columns) ** 0.5 * original_length
        basis[..., j] = torch.where(fresh, column / length.clamp_min(1e-30), 0.0)
    return basis


def factor(state: torch.Tensor, rank: int, iterations: int = 2, orthonormal=_orthonormal):
    """Near-best rank-`rank` factors of dense states `[..., value_dim, key_dim]`.

    Subspace iteration: start from `rank` random mixtures of the state's rows, then repeatedly
    multiply by the state and re-orthonormalise, which turns the basis towards the state's
    strongest directions, and with enough rounds exactly onto them. After the default two the
    error is typically within 10% of the best possible one; what is missed lies in the weakest
    kept directions, which hold little energy.

    Deliberately free of eigen- and singular-value solvers. They would give the exact optimum,
    but PyTorch's batched GPU solvers are slow for full states and fail to converge on some
    strongly graded matrices, which real states are.

    `orthonormal` may be a faster implementation of `_orthonormal` (the SGLang plug-in passes
    its fused kernel).
    """
    state = state.float()
    basis = orthonormal(state.mT @ _probe(state.shape[-2], rank, state.device))
    for _ in range(iterations):
        basis = orthonormal(state.mT @ (state @ basis))
    return state @ basis, basis


def _drop_weakest_direction(left, right, new_left, new_right):
    left = torch.cat([left, new_left[..., None]], dim=-1)
    right = torch.cat([right, new_right[..., None]], dim=-1)
    # With orthonormal `right` columns, the singular directions of the state are the
    # eigenvectors of the small matrix `left.T @ left`. Its SVD is that eigendecomposition,
    # strongest first; unlike `torch.linalg.eigh`, the GPU SVD switches to a slower solver for
    # matrices its fast one cannot handle instead of raising.
    directions, energy, _ = torch.linalg.svd(left.mT @ left)
    rank = left.shape[-1] - 1
    # An empty direction may be any mix of empty slots and unused basis vectors; zeroing it
    # keeps the remaining columns of `right` orthonormal.
    directions = directions[..., :rank] * (energy[..., :rank] > energy[..., :1] * negligible(left))[..., None, :]
    return left @ directions, right @ directions


def _replace_weakest_column(left, right, new_left, new_right):
    energy = left.square().sum(-2)  # [..., rank]
    weakest = energy.argmin(-1, keepdim=True)
    stronger = new_left.square().sum(-1, keepdim=True) > energy.gather(-1, weakest)
    swap = (torch.arange(left.shape[-1], device=left.device) == weakest) & stronger
    swap = swap[..., None, :]
    return torch.where(swap, new_left[..., None], left), torch.where(swap, new_right[..., None], right)


def _rotate_pairs(left, right):
    """One round of one-sided Jacobi rotations on disjoint pairs of columns.

    Column `i` is paired with column `rank - 1 - i`. Each pair of `left` columns is rotated
    until the two are orthogonal, and `right` gets the same rotation, so neither the state
    nor the invariant changes. Rounds over changing pairs converge to `left` holding the
    state's singular directions scaled by their singular values (the Jacobi SVD method).
    """
    half = left.shape[-1] // 2

    def pairs(x):  # the first columns, and their partners counted from the other end
        return x[..., :half], x[..., x.shape[-1] - half :].flip(-1)

    first, second = pairs(left)
    overlap = (first * second).sum(-2)
    # Tangent of the angle that diagonalises [[|first|^2, overlap], [overlap, |second|^2]].
    slope = ((second * second).sum(-2) - (first * first).sum(-2)) / (2 * overlap)
    tangent = torch.where(slope >= 0, 1.0, -1.0) / (slope.abs() + (1 + slope * slope).sqrt())
    tangent = torch.where(overlap != 0, tangent, 0.0)
    cosine = (1 + tangent * tangent).rsqrt()[..., None, :]
    sine = cosine * tangent[..., None, :]

    def rotate(x):
        first, second = pairs(x)
        middle = x[..., half : x.shape[-1] - half]  # the unpaired column of an odd rank
        return torch.cat([cosine * first - sine * second, middle, (sine * first + cosine * second).flip(-1)], dim=-1)

    return rotate(left), rotate(right)


def _rotate_then_replace(left, right, new_left, new_right):
    left, right = _replace_weakest_column(*_rotate_pairs(left, right), new_left, new_right)

    def advance(x):  # the first column stays, the others move on by one
        return torch.cat([x[..., :1], x[..., -1:], x[..., 1:-1]], dim=-1)

    # A round-robin schedule: over `rank - 1` tokens every column meets every other one.
    return advance(left), advance(right)


RULES = {"svd": _drop_weakest_direction, "greedy": _replace_weakest_column, "rotate": _rotate_then_replace}


def step(left, right, query, key, value, decay, beta, rule: str):
    """One token of the gated delta rule on factored states.

    `left` `[..., value_dim, rank]`, `right` `[..., key_dim, rank]`; `query` and `key`
    `[..., key_dim]` already normalised (and the query scaled); `value` `[..., value_dim]`;
    `decay` (the forget gate, between 0 and 1) and `beta` (the write strength) `[...]`.
    Returns the layer output `[..., value_dim]` and the new factors.

    The dense rule is `S = decay * S`, `write = beta * (value - S @ key)`,
    `S = S + write key^T`, `output = S @ query`. The output computed here is exactly that;
    only the state carried to the next token is cut back to `rank` directions.
    """
    left = left * decay[..., None, None]
    coordinates = right.mT @ key[..., None]  # the key seen from the basis, [..., rank, 1]
    write = beta[..., None] * (value - (left @ coordinates)[..., 0])
    output = (left @ (right.mT @ query[..., None]))[..., 0] + write * (key * query).sum(-1, keepdim=True)

    # The part of the key inside the basis is written into the existing columns ...
    left = left + write[..., None] * coordinates.mT
    # ... and the part outside becomes one new direction.
    outside = key - (right @ coordinates)[..., 0]
    length = outside.norm(dim=-1, keepdim=True)
    # A key that lies (numerically) inside the basis adds no direction; its leftover is
    # rounding noise and must not be normalised into a basis vector.
    fresh = length > negligible(key) ** 0.5
    new_left = torch.where(fresh, write * length, 0.0)
    new_right = torch.where(fresh, outside / length.clamp_min(1e-30), 0.0)
    return output, *RULES[rule](left, right, new_left, new_right)
