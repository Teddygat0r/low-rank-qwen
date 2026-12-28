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
* `weakest`: like `svd`, but the weakest direction is found approximately, by a few steps of inverse
  iteration. This is the rule of ReBasis (arXiv 2612.27979). It is the default, which names leave out:
  `adaptive-r16-bf16`. States that are cut back every few tokens need another way to drop several
  directions at once; the one of our CUDA kernels is described in `sglang_adaptive/cuda/cut.h`.

Invariant: the columns of `right` are orthonormal, or zero where a slot is empty (then the
matching `left` column is zero too). That makes the energy of the state the sum of the
squared entries of `left`, which is what all rules rank directions by.

Between tokens the factors may be stored in bfloat16, half the size of float32 (`round_factors`).
Rounding then bends the basis a little at every token, so something has to repair it: `rotate` does
so for the pairs it rotates, and `weakest` gets one column repaired per token (`_repair_column`).

Pure PyTorch on tensors with any leading dimensions; used by the PyTorch reference
(`hf_reference`) and by the SGLang plug-in (`sglang_adaptive`).
"""

from __future__ import annotations

import dataclasses
import functools
import re

import torch

DEFAULT_RULE = "weakest"


def negligible(dtype: torch.dtype) -> float:
    """Share of the strongest direction's energy below which a direction counts as empty.

    It is the rounding precision of a Gram matrix in `dtype` (about 1e-6 in float32), so nothing
    measurable is lost.
    """
    return 10 * torch.finfo(dtype).eps


@dataclasses.dataclass(frozen=True)
class AdaptiveState:
    """A per-request low-rank state configuration, named like `adaptive-r16-greedy`.

    `adaptive-r16-greedy-bf16` stores the factors in bfloat16. `adaptive-u16` has uneven
    ranks that take the memory of rank 16 everywhere (`uneven.py`); `rank` is then their average.
    `adaptive-u12-bf16-w8` cuts the states back every 8 tokens only and keeps the tokens in
    between in a buffer. `adaptive-u12-fastrebase-bf16-w8` does so with the update of FastRebase.
    `adaptive-u16-int8-w8` keeps states and buffer in int8, with a scale per 32 numbers, except for
    the strongest direction of each state (`sglang_adaptive/delayed.py`).
    `adaptive-u12-int8-w8-r16` may also give a state rank 16, which without `-r16` only other periods do.
    `-w12` is meant for guessing (`sglang_adaptive/guessing.py`): three checks of 4 tokens, about 9 of them right.
    """

    rank: int
    rule: str
    dtype: torch.dtype = torch.float32
    uneven: bool = False
    period: int = 1
    rank_16: bool = False

    def __post_init__(self):
        if self.rule not in [*RULES, "fastrebase"]:
            raise ValueError(f"unknown rule {self.rule!r}, expected one of {sorted([*RULES, 'fastrebase'])}")
        if self.rule == "fastrebase" and self.period == 1:
            raise ValueError("FastRebase's rule only exists for states that are cut back every few tokens")
        if self.rule == "svd" and self.dtype != torch.float32:
            raise ValueError("nothing repairs the basis of the svd rule, which bfloat16 rounding would wear out")
        if self.uneven and self.rule not in ("weakest", "fastrebase"):
            raise ValueError("uneven ranks are only built for the weakest and fastrebase rules")
        if self.period not in (1, 4, 8, 12, 16) or (self.period > 1 and self.rule not in ("weakest", "fastrebase")):
            raise ValueError("states can be cut back every 4, 8, 12 or 16 tokens, by the weakest or fastrebase rule")
        if self.dtype == torch.int8 and not (self.uneven and self.rule == "weakest" and self.period in (4, 8, 12)):
            raise ValueError("int8 is only built for uneven ranks and the weakest rule, cut back every 4 to 12 tokens")
        if self.rank_16 and not (self.uneven and self.period in (4, 8, 12)):
            raise ValueError("-r16 is for uneven ranks cut back every 4 to 12 tokens; the others have rank 16 anyway")

    @classmethod
    def parse(cls, name: str) -> AdaptiveState | None:
        """The configuration called `name`, or None if `name` is not an adaptive configuration."""
        match = re.fullmatch(r"adaptive-([ru])(\d+)(?:-([a-z]+))?(?:-(bf16|int8))?(?:-w(\d+))?(-r16)?", name)
        if not match:
            return None
        dtype = {"bf16": torch.bfloat16, "int8": torch.int8, None: torch.float32}[match[4]]
        period, rank_16 = int(match[5] or 1), match[6] is not None
        return cls(
            int(match[2]), match[3] or DEFAULT_RULE, dtype, uneven=match[1] == "u", period=period, rank_16=rank_16
        )

    @property
    def name(self) -> str:
        kind = "u" if self.uneven else "r"
        name = f"adaptive-{kind}{self.rank}" + ("" if self.rule == DEFAULT_RULE else f"-{self.rule}")
        name += {torch.bfloat16: "-bf16", torch.int8: "-int8"}.get(self.dtype, "")
        return name + (f"-w{self.period}" if self.period > 1 else "") + ("-r16" if self.rank_16 else "")

    @property
    def columns(self) -> int:
        """Columns a state takes in the SGLang pool: the kernels need a power of two.

        Ranks 15 and 7 are those of the ReBasis paper. It stores the column that the new direction
        goes into along with the state, so its rank 15 takes the memory of our rank 16. We leave
        the last column empty for them. With uneven ranks this is the average over all states. A
        buffered token takes as much as a column. In int8 there is one more, for the strongest direction.
        """
        columns = self.rank if self.uneven else 1 << (self.rank - 1).bit_length()
        return columns + (self.period if self.period > 1 else 0) + (self.dtype == torch.int8)

    @property
    def repairs_in_turn(self) -> bool:
        """Whether `step` has to repair one column per token.

        In float32 the reflections of `weakest` keep the basis to 1e-5 by themselves over 8192 tokens.
        In bfloat16, without repair, 2% of the states ended in NaN on the same texts.
        """
        return self.rule == "weakest" and self.dtype != torch.float32 and self.period == 1

    def state_bytes(self, layers: int, heads: int, value_dim: int, key_dim: int) -> int:
        """Bytes of recurrent state per request: both factors of every head."""
        scales = 2 * (value_dim + key_dim) // 32 if self.dtype == torch.int8 else 0
        return layers * heads * ((value_dim + key_dim) * self.dtype.itemsize + scales) * self.columns


def empty(batch_shape: tuple[int, ...], value_dim: int, key_dim: int, rank: int, device=None):
    """Factors of all-zero states."""
    return (
        torch.zeros(*batch_shape, value_dim, rank, device=device),
        torch.zeros(*batch_shape, key_dim, rank, device=device),
    )


@functools.cache
def rounding_generator(device: torch.device) -> torch.Generator:
    """The random numbers for rounding, apart from PyTorch's shared ones, from which the server picks its tokens.

    With uneven ranks on several GPUs, each GPU rounds another amount of numbers. Drawn from the shared generator, they
    would leave it in another place on every GPU: the GPUs would pick different tokens for the same request, and wait
    for each other forever once one of them believes that the request has ended.
    """
    return torch.Generator(device).manual_seed(0)


def round_factors(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Float32 `x` as it reads back after being stored in `dtype`.

    bfloat16 keeps 8 significant bits, and the factors are stored again after every token.
    Rounding to the nearest value would undo every change below 0.2 to 0.4% of an entry, always:
    a head that forgets 0.1% per token would never forget at all, and a quarter of Qwen3.5's
    heads are that slow. So each entry goes up or down at random, with the odds that make the
    stored value right on average.
    """
    if dtype == torch.float32:
        return x
    assert dtype == torch.bfloat16, dtype
    # bfloat16 is the upper half of a float32. Adding a random lower half carries over into the
    # upper one with a probability equal to the part that is cut off.
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint(2**16, bits.shape, generator=rounding_generator(x.device), dtype=bits.dtype, device=x.device)
    return ((bits + noise) & ~0xFFFF).view(torch.float32)


def dense_step(state, query, key, value, decay, beta):
    """One token of the gated delta rule on dense states `[..., value_dim, key_dim]`; arguments as in `step`."""
    state = state * decay[..., None, None]
    write = beta[..., None] * (value - (state @ key[..., None])[..., 0])
    state = state + write[..., None] * key[..., None, :]
    return (state @ query[..., None])[..., 0], state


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
        fresh = length > negligible(columns.dtype) ** 0.5 * original_length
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
    directions = directions[..., :rank] * (energy[..., :rank] > energy[..., :1] * negligible(left.dtype))[..., None, :]
    return left @ directions, right @ directions


def _replace_weakest_column(left, right, new_left, new_right):
    energy = left.square().sum(-2)  # [..., rank]
    weakest = energy.argmin(-1, keepdim=True)
    stronger = new_left.square().sum(-1, keepdim=True) > energy.gather(-1, weakest)
    swap = (torch.arange(left.shape[-1], device=left.device) == weakest) & stronger
    swap = swap[..., None, :]
    return torch.where(swap, new_left[..., None], left), torch.where(swap, new_right[..., None], right)


def _swap_pairs(x: torch.Tensor) -> torch.Tensor:
    """Every column in the place of its partner. Columns 0 and 1 are a pair, 2 and 3, and so on.

    The last of an odd number of columns is its own partner.
    """
    columns = x.shape[-1]
    return x[..., [i ^ 1 if i ^ 1 < columns else i for i in range(columns)]]


def _pair_overlap(x: torch.Tensor) -> torch.Tensor:
    """The dot product of every column with its partner, `[..., columns]`; 0 for one without a partner."""
    overlap = (x * _swap_pairs(x)).sum(-2)
    if x.shape[-1] % 2:
        overlap[..., -1] = 0
    return overlap


def _repair_pairs(left, right):
    """Bring the columns of `right` back to unit length and at right angles, pair by pair; the state stays.

    Rotations preserve whatever errors `right` has, so rounding errors would add up over a long
    text, and a basis that is not orthonormal makes the next errors larger still. The pairs are
    those of `_rotate_pairs`, so every two columns meet again within `rank - 1` tokens. One
    Newton step is enough for the errors of so few tokens: `right` is multiplied by
    `(3 - G) / 2` and `left` by `(1 + G) / 2`, where `G` is the pair's Gram matrix. The two
    factors cancel up to the square of the error.
    """
    size = right.square().sum(-2, keepdim=True)
    size = torch.where(size > 0, size, 1.0)  # empty columns stay empty
    half_overlap = _pair_overlap(right)[..., None, :] / 2
    return (
        left * ((1 + size) / 2) + _swap_pairs(left) * half_overlap,
        right * ((3 - size) / 2) - _swap_pairs(right) * half_overlap,
    )


def _repair_column(left, right, column: int):
    """Bring one column of `right` back to unit length and at right angles to all others; the state stays.

    The same Newton step as in `_repair_pairs`, for one row of the Gram matrix `G` of `right`: the
    column loses its overlaps with the others, and what `left` holds for it is spread over them
    accordingly. Taking the columns in turn, an error lives for at most `rank` tokens.
    """
    chosen = torch.arange(right.shape[-1], device=right.device) == column
    left_column, right_column = left[..., column], right[..., column]
    overlap = (right * right_column[..., None]).sum(-2)
    size = overlap[..., column, None]
    overlap = torch.where(chosen, 0.0, overlap)
    repaired = right_column * ((3 - size) / 2) - (right * overlap[..., None, :]).sum(-1)
    # An empty column is all zeros on both sides, and stays so.
    left = left + left_column[..., None] * torch.where(chosen, (size - 1) / 2, overlap)[..., None, :]
    return left, torch.where(chosen, repaired[..., None], right)


def _rotate_pairs(left, right):
    """One round of one-sided Jacobi rotations on disjoint pairs of columns (see `_swap_pairs`).

    Each pair of `left` columns is rotated until the two are orthogonal, and `right` gets the
    same rotation, so neither the state nor the invariant changes. Rounds over changing pairs
    converge to `left` holding the state's singular directions scaled by their singular values
    (the Jacobi SVD method).
    """
    energy, overlap = left.square().sum(-2), _pair_overlap(left)
    first = torch.arange(left.shape[-1], device=left.device) % 2 == 0
    # Tangent of the angle that diagonalises [[|first|^2, overlap], [overlap, |second|^2]].
    gap = _swap_pairs(energy) - energy
    slope = torch.where(first, gap, -gap) / (2 * overlap)
    tangent = torch.where(slope >= 0, 1.0, -1.0) / (slope.abs() + (1 + slope * slope).sqrt())
    tangent = torch.where(overlap != 0, tangent, 0.0)
    cosine = (1 + tangent * tangent).rsqrt()[..., None, :]
    sine = cosine * torch.where(first, -tangent, tangent)[..., None, :]
    return cosine * left + sine * _swap_pairs(left), cosine * right + sine * _swap_pairs(right)


@functools.cache
def _next_round(rank: int) -> list[int]:
    """Where each column comes from when the pairs change: after `rank - 1` rounds all columns have met.

    The usual round-robin: players sit on a circle, the first stays, the others move on by one
    seat, and seat `i` plays seat `rank - 1 - i`. Here opposite seats are neighbouring columns.
    """
    seats = [seat for i in range(rank // 2) for seat in (i, rank - 1 - i)] + [rank // 2] * (rank % 2)
    return [seats.index({0: 0, 1: rank - 1}.get(seat, seat - 1)) for seat in seats]


def _rotate_then_replace(left, right, new_left, new_right):
    left, right = _rotate_pairs(*_repair_pairs(left, right))
    left, right = _replace_weakest_column(left, right, new_left, new_right)
    source = _next_round(left.shape[-1])
    return left[..., source], right[..., source]


def _weakest_direction(gram: torch.Tensor) -> torch.Tensor:
    """Approximately the eigenvector `[..., n]` of the smallest eigenvalue of `gram` `[..., n, n]`.

    Three inverse iterations. The small multiple of the identity keeps the inverse finite when a
    column is empty; directions weaker than that hold nothing measurable.

    The start is the column with the largest entry on the inverse's diagonal: the one that is
    weakest once the others are accounted for. (The ReBasis paper does not name its start. A
    fixed one, such as all ones, now and then is nearly at right angles to the answer, and three
    rounds then end somewhere else. An empty column is found exactly this way.)
    """
    size = gram.shape[-1]
    # Relative to the whole state's energy, or the inverse of a tiny state would overflow.
    gram = gram / gram.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)[..., None, None]
    inverse = torch.linalg.inv(gram + negligible(gram.dtype) * torch.eye(size, device=gram.device, dtype=gram.dtype))
    start = inverse.diagonal(dim1=-2, dim2=-1).argmax(dim=-1)
    direction = torch.nn.functional.one_hot(start, size).to(gram.dtype)
    for _ in range(3):
        direction = (inverse @ direction[..., None])[..., 0]
        direction = direction / direction.norm(dim=-1, keepdim=True)
    return direction


def _reflect_weakest_out(left, right, new_left, new_right):
    """The drop rule of ReBasis (arXiv 2612.27979, appendix C), rebuilt from the paper's description.

    The new direction becomes one more column, a reflection turns the weakest direction of all
    columns into its place, and that column is dropped. Reflections keep the state and the space
    that `right` spans, so only the weakest direction is lost.

    The paper stores the extra column too and counts it in the memory but not in the rank: its
    r15 takes the memory of our rank 16 and holds one direction less.
    """
    left = torch.cat([left, new_left[..., None]], dim=-1)
    right = torch.cat([right, new_right[..., None]], dim=-1)
    normal = _weakest_direction(left.mT @ left)
    last = torch.arange(left.shape[-1], device=left.device) == left.shape[-1] - 1
    normal = normal + last * torch.where(normal[..., -1:] >= 0, 1.0, -1.0)  # of the mirror between the two
    normal = normal / normal.norm(dim=-1, keepdim=True)

    def reflect_and_drop(x):
        return (x - 2 * (x @ normal[..., None]) * normal[..., None, :])[..., :-1]

    return reflect_and_drop(left), reflect_and_drop(right)


RULES = {
    "svd": _drop_weakest_direction,
    "greedy": _replace_weakest_column,
    "rotate": _rotate_then_replace,
    "weakest": _reflect_weakest_out,
}


def step(left, right, query, key, value, decay, beta, rule: str, turn: int | None = None):
    """One token of the gated delta rule on factored states.

    `left` `[..., value_dim, rank]`, `right` `[..., key_dim, rank]`; `query` and `key`
    `[..., key_dim]` already normalised (and the query scaled); `value` `[..., value_dim]`;
    `decay` (the forget gate, between 0 and 1) and `beta` (the write strength) `[...]`.
    Returns the layer output `[..., value_dim]` and the new factors.

    With `turn`, a number that goes up by one per token, one column of the basis is repaired per
    token (see `AdaptiveState.repairs_in_turn`).

    The dense rule is `S = decay * S`, `write = beta * (value - S @ key)`,
    `S = S + write key^T`, `output = S @ query`. The output computed here is exactly that;
    only the state carried to the next token is cut back to `rank` directions.
    """
    left = left * decay[..., None, None]
    coordinates = right.mT @ key[..., None]  # the key seen from the basis, [..., rank, 1]
    write = beta[..., None] * (value - (left @ coordinates)[..., 0])
    output = (left @ (right.mT @ query[..., None]))[..., 0] + write * (key * query).sum(-1, keepdim=True)

    # Split the key into a part inside the basis and a part outside. Most keys lie almost inside,
    # so the part outside is a small difference of large numbers. Scaled up to unit length it
    # would carry their rounding errors into the basis; splitting it once more removes them.
    outside = key[..., None] - right @ coordinates
    correction = right.mT @ outside
    outside = (outside - right @ correction)[..., 0]
    # The part inside is written into the existing columns, the part outside becomes one new direction.
    left = left + write[..., None] * (coordinates + correction).mT
    length = outside.norm(dim=-1, keepdim=True)
    # The columns are never perfectly at right angles, least of all in bfloat16. The new direction
    # inherits their error times `|correction| / length`. Above 1 that would let the error grow from
    # token to token until the state breaks, so a key that adds too little adds no direction.
    fresh = length > 2 * correction.norm(dim=-2)
    new_left = torch.where(fresh, write * length, 0.0)
    new_right = torch.where(fresh, outside / length.clamp_min(1e-30), 0.0)
    if turn is not None:
        left, right = _repair_column(left, right, turn % left.shape[-1])
    return output, *RULES[rule](left, right, new_left, new_right)
