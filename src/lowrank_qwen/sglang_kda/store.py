"""KDA states as per-request low-rank factors that are cut back every few tokens: `lowrank_qwen.kda` in the server.

The layout of the pool is that of `sglang_adaptive.delayed`: a few rows `left | right` for what is stored, and one row
per token since the last fold. Three things differ, all because KDA's gates have one number per head and key coordinate:

* `decays` `[layers, 2, slots, heads, key_dim]` takes the place of `totals`: the product `D` of all gates since the
  last fold. A token's row is `write | key / D`, and queries and keys are multiplied by `D` before they read
  anything. All programs of a state read `D` and one of them stores the next, so there are two copies, used in turn.
* `marks` `[layers, slots]` has one bit per row of the buffer that says whether it is in use, as there is no weight that
  could mark it as empty, and in bit `COPY` which of the two copies of `D` is current.
* `D` changes the lengths of the rows and the angles between them, so a fold does not start from a basis. It
  measures all overlaps anyway; the rows are brought to unit length first, or rows that are nearly forgotten would drown in
  the ridge of the Cholesky factorisation.

A cut keeps the directions with the most energy, or with `weights` those that matter most later on: a factor per
value and per key coordinate of every state (`scripts/state_costs.py`). They only take part in measuring the overlaps. What
is stored are sums of the old rows as they are, so nothing changes for the tokens that read them.

The gate is KDA's own, or with a lower bound that of Kimi K3 (`gate_bound`).

In int8 the stored rows are those of `delayed`: after a fold they are plain numbers, as `D` is 1. But under one scale per 32
numbers `key / D` would lose the channels that remember next to those that forget. So a row of the buffer is `write` in
int8 and `key / D` in bfloat16, `TOKEN_ROW` numbers, and 8 of them take the space of 12 stored rows. (LeapQuant, which has
8-bit KDA states too, also keeps the keys of its buffer in bfloat16, but undecayed and next to the decays of every token.)
Only the CUDA kernels read and write this format, with a buffer of 8 rows.

States of full size, those that matter most to the output, need more digits than one scale per 32 numbers leaves them:
the error of their heads was 30 times that of bfloat16 and grew with the text. They follow LeapQuant (arXiv
2609.38166): 4 strong directions in bfloat16, found anew at every write-back, and the rest in int8 with a scale per line
and one per key channel (`pack_full`). That takes 5 rows more, for which `rows_beside` makes room.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from lowrank_qwen import adaptive, kda, uneven
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_adaptive.delayed import (
    APPEND_WARPS,
    CHUNK,
    INT8_ROW,
    DelayedStore,
    _drop_weakest,
    _store_rows,
    _strongest_column_first,
    pack_int8,
    unpack_int8,
)
from lowrank_qwen.sglang_adaptive.kernels import DENSE_ROWS, _round_randomly, gram_schmidt
from lowrank_qwen.sglang_baselines.kernels import _matmul

COPY = 16  # the bit after those of the longest buffer
COPY_BIT = tl.constexpr(COPY)  # for kernels
NEGLIGIBLE_LENGTH = 1e-12  # of a row's `right`, which had length 1 when it was written

# A row of the buffer next to states in int8, in bfloat16 numbers of the pool: 128 int8 numbers and their 4 scales, 4 unused
# numbers, so that threads can load 16 bytes at once, and the 128 of `key / D` from `TOKEN_RIGHT` on.
TOKEN_ROW, TOKEN_RIGHT = 200, 72


def pack_tokens(rows: torch.Tensor) -> torch.Tensor:
    """`write | key / D` `[..., 256]` as `[..., TOKEN_ROW]` bfloat16 numbers."""
    write, key = rows.split(128, dim=-1)
    packed = pack_int8(write)
    return torch.cat([F.pad(packed, (0, TOKEN_RIGHT - packed.shape[-1])), key.bfloat16()], dim=-1)


def unpack_tokens(rows: torch.Tensor) -> torch.Tensor:
    return torch.cat([unpack_int8(rows, 128), rows[..., TOKEN_RIGHT:].float()], dim=-1)


# A state of full size in int8, in bfloat16 numbers: 128 lines of 128 int8 numbers, a scale per line, `right` of the
# directions, `left`, a scale per key channel, and 32 bits from which the shifts are made (`cuda/full_layout.h`).
DIRECTIONS = 4
FULL_PARTS = (128 * 64, 128, DIRECTIONS * 128, DIRECTIONS * 128, 128, 2)
SECOND_PIECE = 6  # rows, next to the `uneven.DENSE` that every full-size state has
FULL_ROW = (uneven.DENSE + SECOND_PIECE) * INT8_ROW


def _shifts(starts: torch.Tensor) -> torch.Tensor:
    """What the numbers of every key channel are shifted by `[..., 1, 128]`, from -1/2 to 1/2, for 32 bits `[...]`."""
    spread = (starts.long()[..., None, None] + torch.arange(128, device=starts.device) * 0x9E3779B9) % 2**32
    return torch.where(spread < 2**31, spread, spread - 2**32).float() / 2**32


def _reordered(numbers: torch.Tensor) -> torch.Tensor:
    """The numbers of every line `[..., 128, 8, 16]` from their own order to that of the pool, or back, which is the same."""
    lines = torch.arange(128, device=numbers.device)[:, None]
    return numbers[..., lines, torch.arange(8, device=numbers.device) ^ (lines & 7), :]


def pack_full(states: torch.Tensor) -> torch.Tensor:
    """States `[..., 128, 128]` as `[..., FULL_ROW]` bfloat16 numbers.

    A number n stands for `(n - shift) by_line by_key`. With another shift at every write-back, rounding to the nearest is
    right on average, with half the squared error of rounding at random. Without the shift, channels that fade slowly would
    not fade: rounding would undo every change below half a step, always.
    """
    states, device, generator = states.float(), states.device, adaptive.rounding_generator(states.device)
    left, right = (x.bfloat16() for x in adaptive.factor(states.contiguous(), DIRECTIONS, orthonormal=gram_schmidt))
    rest = states - left.float() @ right.float().mT
    by_key = rest.abs().mean(-2, keepdim=True).clamp_min(1e-30).sqrt().bfloat16()
    scaled = rest / by_key.float()
    by_line = (scaled.abs().amax(-1, keepdim=True) / 126).clamp_min(1e-30).bfloat16()
    starts = torch.randint(-(2**31), 2**31, states.shape[:-2], generator=generator, dtype=torch.int32, device=device)
    numbers = (scaled / by_line.float() + _shifts(starts)).round().to(torch.int8).unflatten(-1, (8, 16))
    parts = [_reordered(numbers).flatten(-3).contiguous().view(torch.bfloat16), by_line, right.mT, left.mT, by_key]
    parts = [x.flatten(states.dim() - 2) for x in parts] + [starts[..., None].view(torch.bfloat16)]
    return F.pad(torch.cat(parts, dim=-1), (0, FULL_ROW - sum(FULL_PARTS)))


def unpack_full(packed: torch.Tensor) -> torch.Tensor:
    numbers, by_line, right, left, by_key, starts = packed[..., : sum(FULL_PARTS)].split(FULL_PARTS, dim=-1)
    numbers = _reordered(numbers.contiguous().view(torch.int8).unflatten(-1, (128, 8, 16))).flatten(-2).float()
    rest = (numbers - _shifts(starts.contiguous().view(torch.int32)[..., 0])) * by_line.float()[..., None]
    left, right = (x.float().unflatten(-1, (DIRECTIONS, 128)) for x in (left, right))
    return rest * by_key.float()[..., None, :] + left.mT @ right


NEEDS_CUDA = "int8 for KDA needs LOWRANK_QWEN_CUDA=decode,fold, a write-back every 8 tokens and cuts without weights"


@triton.jit
def _load_token(
    mixed,
    a,
    b,
    A_log,
    dt_bias,
    scale,
    gate_bound,
    least,
    i_request,
    i_head,
    rows,
    KEY_HEADS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BOUNDED_GATE: tl.constexpr,
):
    """`sglang_adaptive.kernels._load_token` with KDA's gates: `decay` is `[K]` (see `kda.bounded` for `least`)."""
    i_key_head, o_k = i_head // (HEADS // KEY_HEADS), tl.arange(0, K)
    row = mixed + i_request * (2 * KEY_HEADS * K + HEADS * V)
    query = tl.load(row + i_key_head * K + o_k).to(tl.float32)
    key = tl.load(row + (KEY_HEADS + i_key_head) * K + o_k).to(tl.float32)
    value = tl.load(row + 2 * KEY_HEADS * K + i_head * V + rows).to(tl.float32)
    query = query / tl.sqrt(tl.sum(query * query) + 1e-6) * scale
    key = key / tl.sqrt(tl.sum(key * key) + 1e-6)

    x = tl.load(a + (i_request * HEADS + i_head) * K + o_k).to(tl.float32)
    x += tl.load(dt_bias + i_head * K + o_k).to(tl.float32)
    rate = tl.exp(tl.load(A_log + i_head).to(tl.float32))
    if BOUNDED_GATE:
        log_decay = gate_bound / (1.0 + tl.exp(-rate * x))
    else:
        log_decay = -rate * tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    decay = tl.exp(tl.maximum(log_decay, least))
    beta = 1.0 / (1.0 + tl.exp(-tl.load(b + i_request * HEADS + i_head).to(tl.float32)))
    return query, key, value, decay, beta


@triton.jit
def _append_kernel(
    mixed,
    a,
    b,
    A_log,
    dt_bias,
    out,
    pool,
    decays,
    marks,
    slots,
    position,
    heads,
    first_rows,
    ranks,
    scale,
    gate_bound,
    least,
    n_slots,
    slot_rows,
    buffer_row,
    MEMBERS: tl.constexpr,
    KEY_HEADS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    PERIOD: tl.constexpr,
    DENSE: tl.constexpr,
    ROWS: tl.constexpr,
    CHUNK: tl.constexpr,
    BOUNDED_GATE: tl.constexpr,
):
    """One token: read the state, append `write | key / D`. For `ROWS` of the `V` value rows of a state per program."""
    i_state, i_rows = tl.program_id(0) // (V // ROWS), tl.program_id(0) % (V // ROWS)
    i_request, i_member = i_state // MEMBERS, i_state % MEMBERS
    i_head = tl.load(heads + i_member)
    o_k, o_v, o_c = tl.arange(0, K), i_rows * ROWS + tl.arange(0, ROWS), tl.arange(0, CHUNK)
    p_out = out + (i_request * HEADS + i_head) * V + o_v
    slot = tl.load(slots + i_request).to(tl.int64)
    if slot >= 0:
        query, key, value, decay, beta = _load_token(
            mixed, a, b, A_log, dt_bias, scale, gate_bound, least, i_request, i_head, o_v,
            KEY_HEADS, HEADS, K, V, BOUNDED_GATE,
        )  # fmt: skip
        mark = tl.load(marks + slot)
        current = ((mark >> COPY_BIT) & 1).to(tl.int64)
        p_decay = decays + (slot * HEADS + i_head) * K + o_k
        decay *= tl.load(p_decay + current * n_slots * HEADS * K)
        # From here on `D` is part of what reads, and the stored rows count as they are.
        reader, at = query * decay, key * decay

        first_row = tl.load(first_rows + i_member) + slot * slot_rows
        if DENSE:
            stored = tl.load(pool + first_row * (V + K) + o_v[:, None] * K + o_k[None, :]).to(tl.float32)
            at_query, at_key = tl.sum(stored * reader[None, :], axis=1), tl.sum(stored * at[None, :], axis=1)
        else:
            at_query, at_key = tl.zeros([ROWS], dtype=tl.float32), tl.zeros([ROWS], dtype=tl.float32)
            for start in range(0, tl.load(ranks + i_member), CHUNK):
                p_rows = pool + (first_row + start + o_c)[:, None] * (V + K)
                right = tl.load(p_rows + V + o_k[None, :]).to(tl.float32)
                left = tl.load(p_rows + o_v[None, :]).to(tl.float32)
                at_query += tl.sum(left * tl.sum(right * reader[None, :], axis=1)[:, None], axis=0)
                at_key += tl.sum(left * tl.sum(right * at[None, :], axis=1)[:, None], axis=0)

        first_token, filled = buffer_row + slot * slot_rows + i_head * PERIOD, tl.load(position)
        for start in range(0, filled, CHUNK):
            present = (((mark >> (start + o_c)) & 1) == 1)[:, None]
            p_rows = pool + (first_token + start + o_c)[:, None] * (V + K)
            right = tl.load(p_rows + V + o_k[None, :], mask=present, other=0.0).to(tl.float32)
            left = tl.load(p_rows + o_v[None, :], mask=present, other=0.0).to(tl.float32)
            at_query += tl.sum(left * tl.sum(right * reader[None, :], axis=1)[:, None], axis=0)
            at_key += tl.sum(left * tl.sum(right * at[None, :], axis=1)[:, None], axis=0)

        write = beta * (value - at_key)
        output = at_query + write * tl.sum(key * query)
        tl.store(p_out, output.to(out.dtype.element_ty))
        p_row = pool + (first_token + filled) * (V + K)
        tl.store(p_row + o_v, write.to(pool.dtype.element_ty))
        if i_rows == 0:
            tl.store(p_row + V + o_k, (key / decay).to(pool.dtype.element_ty))
            tl.store(p_decay + (1 - current) * n_slots * HEADS * K, decay)
    else:
        tl.store(p_out, tl.zeros([ROWS], dtype=out.dtype.element_ty))


@triton.jit
def _find(decays, marks, layer, slot, head, pool_slots, HEADS: tl.constexpr, K: tl.constexpr):
    """Where the current `D` of a state is, and the bits of its buffer."""
    mark = tl.load(marks + layer * pool_slots + slot)
    copy = ((mark >> COPY_BIT) & 1).to(tl.int64)
    return decays + (((layer * 2 + copy) * pool_slots + slot) * HEADS + head) * K, mark


@triton.jit
def _fold_kernel(
    pool,
    decays,
    marks,
    slots,
    layers,
    heads,
    first_rows,
    buffer_rows,
    n_slots,
    slot_rows,
    pool_slots,
    value_weights,
    key_weights,
    negligible,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    R: tl.constexpr,
    PERIOD: tl.constexpr,
    N: tl.constexpr,
    KEPT: tl.constexpr,
    STRIP: tl.constexpr,
    OUT: tl.constexpr,
    BF16: tl.constexpr,
):
    """Cut `R + PERIOD` rows back to `R`, as `delayed._fold_kernel` does, with every `right` multiplied by `D` first."""
    i_member, i_slot = tl.program_id(0) // n_slots, tl.program_id(0) % n_slots
    slot, layer, head = tl.load(slots + i_slot).to(tl.int64), tl.load(layers + i_member), tl.load(heads + i_member)
    p_decay, tokens = _find(decays, marks, layer, slot, head, pool_slots, HEADS, K)
    p_value_weights, p_key_weights = (
        value_weights + (layer * HEADS + head) * V,
        key_weights + (layer * HEADS + head) * K,
    )
    o_n = tl.arange(0, N)
    is_stored, used = o_n < R, o_n < R + PERIOD
    is_new = used & ~is_stored & (((tokens >> tl.maximum(o_n - R, 0)) & 1) == 1)
    first_row = tl.load(first_rows + i_member) + slot * slot_rows
    buffer_row = tl.load(buffer_rows + i_member) + slot * slot_rows
    rows, present = tl.where(is_stored, first_row + o_n, buffer_row + (o_n - R)), (is_stored | is_new)[:, None]
    p_rows = pool + rows[:, None] * (V + K)

    left_gram, right_gram = tl.zeros([N, N], dtype=tl.float32), tl.zeros([N, N], dtype=tl.float32)
    o_strip = tl.arange(0, STRIP)
    for start in range(0, V, STRIP):
        strip = tl.load(p_rows + start + o_strip[None, :], mask=present, other=0.0).to(tl.float32)
        strip *= tl.load(p_value_weights + start + o_strip)[None, :]
        left_gram += _matmul(strip, tl.trans(strip))
    for start in range(0, K, STRIP):
        strip = tl.load(p_rows + V + start + o_strip[None, :], mask=present, other=0.0).to(tl.float32)
        strip *= (tl.load(p_decay + start + o_strip) * tl.load(p_key_weights + start + o_strip))[None, :]
        right_gram += _matmul(strip, tl.trans(strip))
    # The lengths go to the left side. Rows that have become negligible count as empty.
    length = tl.sqrt(tl.sum(tl.where(o_n[:, None] == o_n[None, :], right_gram, 0.0), axis=1))
    alive = length > negligible
    left_weight = tl.where(alive, length, 0.0)
    right_weight = tl.where(alive, 1.0 / tl.where(alive, length, 1.0), 0.0)
    left_gram *= left_weight[:, None] * left_weight[None, :]
    right_gram *= right_weight[:, None] * right_weight[None, :]

    to_left, to_right = _drop_weakest(left_gram, right_gram, used, R, PERIOD, N, KEPT)
    to_left, to_right = to_left * left_weight[None, :], to_right * right_weight[None, :]

    o_r = tl.arange(0, KEPT)
    is_kept = o_r < R
    seed = tl.sum(length, axis=0).to(tl.int32, bitcast=True)
    o_out = tl.arange(0, OUT)
    p_new = pool + (first_row + o_r)[:, None] * (V + K) + o_out[None, :]
    for start in range(0, V, OUT):
        old = tl.load(p_rows + start + o_out[None, :], mask=present, other=0.0).to(tl.float32)
        new = _matmul(to_left, old)
        tl.debug_barrier()  # some of the rows just read are overwritten here
        _store_rows(p_new + start, new, seed, is_kept, BF16)
    for start in range(0, K, OUT):
        old = tl.load(p_rows + V + start + o_out[None, :], mask=present, other=0.0).to(tl.float32)
        new = _matmul(to_right, old * tl.load(p_decay + start + o_out)[None, :])
        tl.debug_barrier()
        _store_rows(p_new + V + start, new, seed, is_kept, BF16)


@triton.jit
def _fold_dense_kernel(
    pool,
    decays,
    marks,
    slots,
    layers,
    heads,
    first_rows,
    buffer_rows,
    n_slots,
    slot_rows,
    pool_slots,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    PERIOD: tl.constexpr,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    BF16: tl.constexpr,
):
    i_state, i_rows = tl.program_id(0) // (V // ROWS), tl.program_id(0) % (V // ROWS)
    i_member, i_slot = i_state // n_slots, i_state % n_slots
    slot, layer = tl.load(slots + i_slot).to(tl.int64), tl.load(layers + i_member)
    p_decay, tokens = _find(decays, marks, layer, slot, tl.load(heads + i_member), pool_slots, HEADS, K)
    o_n, o_k, o_v = tl.arange(0, N), tl.arange(0, K), i_rows * ROWS + tl.arange(0, ROWS)
    decay = tl.load(p_decay + o_k)
    present = (o_n < PERIOD) & (((tokens >> o_n) & 1) == 1)
    p_rows = pool + (tl.load(buffer_rows + i_member) + slot * slot_rows + o_n)[:, None] * (V + K)
    left = tl.load(p_rows + o_v[None, :], mask=present[:, None], other=0.0).to(tl.float32)
    right = tl.load(p_rows + V + o_k[None, :], mask=present[:, None], other=0.0).to(tl.float32)
    p_stored = pool + (tl.load(first_rows + i_member) + slot * slot_rows) * (V + K) + o_v[:, None] * K + o_k[None, :]
    stored = tl.load(p_stored).to(tl.float32) * decay[None, :] + _matmul(tl.trans(left), right * decay[None, :])
    if BF16:
        tl.store(p_stored, _round_randomly(stored, tl.sum(decay, axis=0).to(tl.int32, bitcast=True)))
    else:
        tl.store(p_stored, stored)


def layout(
    config: adaptive.AdaptiveState,
    path: str,
    weighted: bool,
    layers: int,
    heads: int,
    part: tuple[slice, slice] = (slice(None), slice(None)),
):
    """The columns `[layers, heads]` and the weights (or None) of `config`, from what `lowrank_qwen.calibrate` or
    `scripts/state_costs.py --save` wrote (the weights only the latter).

    `part`: the layers and heads that this GPU holds, if several share the model. Every GPU spends the same average on
    its own states, because all have the same room for them.
    """
    saved = torch.load(path, weights_only=True) if weighted or config.uneven else None
    weights = [saved["weights"][side].sqrt()[part] for side in ("values", "keys")] if weighted else None
    if not config.uneven:
        return torch.full((layers, heads), config.rank)[part], weights
    cost = saved["costs"]["weighted" if weighted else "output"]
    if len(cost) != layers * heads:
        raise ValueError(f"{path} holds {len(cost)} states, the model has {layers * heads}")
    cost = cost.view(layers, heads, -1)[part]
    most_dense = len(cost) * (cost.shape[1] * config.rank // uneven.DENSE)
    ranks = uneven.ranks_for(config.period, config.rank_16)
    return uneven.allocate(cost.flatten(0, 1), config.rank, ranks, most_dense).view(cost.shape[:2]), weights


class KdaStore(DelayedStore):
    """`DelayedStore` for KDA. `decode` takes the raw gates `a` `[requests, heads * key_dim]` and `dt_bias` `[heads * key_dim]`.

    A state may also have `key_dim` columns. Nothing is cut off then, so the result has to be that of dense states:
    a slow configuration for tests of everything else.

    `weights`: factors for the value coordinates `[layers, heads, value_dim]` and the key coordinates, or None for 1.
    """

    def __init__(
        self,
        pool,
        key_heads,
        value_dim,
        key_dim,
        columns,
        period,
        gate_bound: float | None = None,
        weights=None,
        int8=False,
    ):
        super().__init__(pool, key_heads, value_dim, key_dim, columns, period, int8=int8)
        if int8:
            assert period == 8 and set(columns.unique().tolist()) <= {4, 8, 16, uneven.DENSE}, NEEDS_CUDA
        # Over 16 tokens `kda.bounded` allows no gate below exp(-5), and 0.7% of an old state is too much to keep.
        assert period <= 8 or (gate_bound or -torch.inf) >= -5, "16 tokens need gates with a lower bound"
        del self.totals
        layers, slots, device = *pool.shape[:2], pool.device
        self.gate_bound, self.least_log_gate = gate_bound, -kda.LARGEST_LOG[torch.float32] / period
        self.decays = torch.ones(layers, 2, slots, self.heads, key_dim, device=device)
        self.marks = torch.zeros(layers, slots, dtype=torch.int32, device=device)
        if weights is None:
            weights = (torch.ones(layers, self.heads, dim) for dim in (value_dim, key_dim))
        # Only their ratios matter; as long as none is above 1, rows do not get longer than `NEGLIGIBLE_LENGTH` assumes.
        self.weights = [(x / x.amax(-1, keepdim=True)).to(device, torch.float32).contiguous() for x in weights]
        self.weighted = any((x != 1).any().item() for x in self.weights)
        assert not (int8 and self.weighted), NEEDS_CUDA
        if self.weighted:
            self.first_cut = None  # the kernel cuts without weights
        # Layer and head of the states in each of `fold_groups`.
        self.fold_members = {
            size: [x.to(device) for x in (self.columns == size).nonzero(as_tuple=True)] for size, *_ in self.fold_groups
        }
        # For the CUDA kernels: where a state's decays are in slot 0 of the first copy, and the marks of its layer.
        self.layer_marks = {size: layer * slots for size, (layer, _) in self.fold_members.items()}
        self.fold_groups = [
            (size, self.layer_marks[size] * 2 * self.heads + self.fold_members[size][1], *rows)
            for size, _, *rows in self.fold_groups
        ]

    def reset(self, slots):
        slots = slots.long()
        self.decays[:, :, slots] = 1
        self.marks[:, slots] = 0

    def after_decode(self, slots):
        slots = slots.long()
        self.marks[:, slots] = (self.marks[:, slots] ^ (1 << COPY)) | (1 << (self.steps % self.period))
        super().after_decode(slots)

    def decode(self, layer, mixed, a, b, A_log, dt_bias, slots, out):
        if "decode" in cuda.ENABLED:
            from lowrank_qwen.sglang_adaptive.cuda.decode import decode

            return decode(self, layer, mixed, a, b, A_log, dt_bias, slots, out)
        self.append(layer, self.append_groups[layer], mixed, a, b, A_log, dt_bias, slots, out)

    def append(self, layer, groups, mixed, a, b, A_log, dt_bias, slots, out):
        if self.int8:
            raise NotImplementedError(NEEDS_CUDA)
        requests, heads, value_dim = out.shape
        assert a.shape == (requests, heads * self.key_dim) and dt_bias.shape == (heads * self.key_dim,)
        assert b.shape == (requests, heads) and mixed.is_contiguous() and a.is_contiguous() and b.is_contiguous()
        for dense, members, first_rows, ranks in groups:
            rows = DENSE_ROWS if dense else value_dim
            _append_kernel[(requests * len(members) * (value_dim // rows),)](
                *(mixed, a, b, A_log, dt_bias, out, self.pool, self.decays[layer], self.marks[layer]),
                *(slots, self.position, members, first_rows, ranks, self.key_dim**-0.5, self.gate_bound or 0.0),
                *(self.least_log_gate, self.pool.shape[1], self.slot_rows),
                self.layer_buffers[layer],
                MEMBERS=len(members),
                KEY_HEADS=self.key_heads,
                HEADS=heads,
                K=self.key_dim,
                V=value_dim,
                PERIOD=self.period,
                DENSE=dense,
                ROWS=rows,
                CHUNK=CHUNK,
                BOUNDED_GATE=self.gate_bound is not None,
                num_warps=APPEND_WARPS,
            )

    @staticmethod
    def rows_of_buffer(period: int, int8: bool) -> int:
        return -(-period * TOKEN_ROW // INT8_ROW) if int8 else period

    @staticmethod
    def rows_beside(columns: torch.Tensor, int8: bool) -> int:
        """For the strongest directions of low-rank states, and the second pieces of the full-size ones."""
        layers, full = len(columns), int((columns == uneven.DENSE).sum())
        rows = columns.numel() + (SECOND_PIECE - 1) * full
        # A state may sit in another layer's rows, but not in the rows of two layers.
        return max(-(-rows // layers), -(-full // layers) * SECOND_PIECE) if int8 else 0

    @classmethod
    def places_beside(cls, columns: torch.Tensor, int8: bool) -> torch.Tensor:
        sizes = torch.where(columns == uneven.DENSE, SECOND_PIECE, 1)
        return uneven.places(sizes, cls.rows_beside(columns, True))

    @classmethod
    def rows_of_slot(cls, columns: torch.Tensor, stored: int, period: int, int8: bool) -> int:
        """Rows of the pool per layer and slot for states of these sizes `[layers, heads]`, with `stored` for their columns."""
        return stored + cls.rows_beside(columns, int8) + columns.shape[1] * cls.rows_of_buffer(period, int8)

    def _full_index(self, layers: slice, layer: torch.Tensor, head: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """The rows of full-size states in int8, both pieces, `[states, requests, rows]`."""
        tables = (self.first_rows, uneven.DENSE), (self.strongest_rows, SECOND_PIECE)
        return torch.cat([self._rows(rows[layers][layer, head], count, slots) for rows, count in tables], dim=-1)

    def fold_group(self, group, slots):
        if self.int8:
            raise NotImplementedError(NEEDS_CUDA)
        size, _, first_rows, buffer_rows, _ = group
        if size == self.key_dim:
            self._fold_exactly(first_rows, buffer_rows, slots)
            return
        inputs = (self.pool, self.decays, self.marks, slots)
        inputs += (*self.fold_members[size], first_rows, buffer_rows, len(slots), self.slot_rows, self.pool.shape[1])
        sizes = dict(HEADS=self.heads, K=self.key_dim, V=self.value_dim, PERIOD=self.period)
        sizes |= dict(BF16=self.pool.dtype == torch.bfloat16)
        programs = len(first_rows) * len(slots)
        if size == uneven.DENSE:
            programs *= self.value_dim // DENSE_ROWS
            _fold_dense_kernel[(programs,)](*inputs, **sizes, N=max(self.period, 8), ROWS=DENSE_ROWS, num_warps=1)
        else:
            rows, kept = (1 << (n - 1).bit_length() for n in (size + self.period, max(size, 4)))
            sizes |= dict(R=size, N=rows, KEPT=kept, STRIP=8, OUT=32 if rows <= 16 else 16)
            _fold_kernel[(programs,)](*inputs, *self.weights, NEGLIGIBLE_LENGTH, **sizes, num_warps=1)

    def _fold_exactly(self, first_rows, buffer_rows, slots):
        """Fold states of `key_dim` columns: one per key coordinate."""
        layer, head = self.fold_members[self.key_dim]
        decay = self._decays(slice(None), slots).transpose(1, 2)[layer, head]
        index = self._rows(first_rows, self.key_dim, slots)
        states = self._product(self._read(index), decay)
        states += self._buffered(buffer_rows, slots, decay, self.marks[layer])
        self._write_rows(index, *self._by_coordinate(states))

    def _by_coordinate(self, states):
        return states, torch.eye(self.key_dim, device=states.device).expand(*states.shape[:-2], -1, -1)

    def _write_rows(self, index, left, right):
        stored = adaptive.round_factors(torch.cat([left, right], dim=-2).mT.float(), self.pool.dtype)
        self.pool.view(-1, self.row)[index] = stored.to(self.pool.dtype)

    def _decays(self, layers: slice, slots: torch.Tensor) -> torch.Tensor:
        """The current `D` `[layers, requests, heads, key_dim]`."""
        decays, slots = self.decays[layers], slots.long()
        layer = torch.arange(len(decays), device=slots.device)[:, None]
        return decays[layer, (self.marks[layers][:, slots].long() >> COPY) & 1, slots]

    def _product(self, rows, decay):
        """The states `[..., value_dim, key_dim]` that `rows` `[..., rows, value_dim + key_dim]` add up to."""
        return rows[..., : self.value_dim].mT @ (rows[..., self.value_dim :] * decay[..., None, :])

    def _buffered(self, buffer_rows, slots, decay, marks):
        """What the buffers add to the states, whose `marks` are `[states, slots]`."""
        present = (marks[:, slots.long(), None] >> torch.arange(self.period, device=slots.device)) & 1 == 1
        rows = self.read_tokens(buffer_rows, slots)
        return self._product(rows.where(present[..., None], 0.0), decay)

    def _tokens(self, buffer_rows: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """Where the numbers of the buffers are in the pool, `[states, requests, period, numbers of a row]`; for int8."""
        starts = (buffer_rows[:, None] + slots.long() * self.slot_rows) * self.row
        numbers = torch.arange(self.period * TOKEN_ROW, device=starts.device).view(self.period, TOKEN_ROW)
        return starts[..., None, None] + numbers

    def read_tokens(self, buffer_rows: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """The rows `write | key / D` of the states whose buffers start at `buffer_rows`, `[states, requests, period, ...]`."""
        if self.int8:
            return unpack_tokens(self.pool.view(-1)[self._tokens(buffer_rows, slots)])
        return self._read(self._rows(buffer_rows, self.period, slots))

    def write_tokens(self, buffer_rows: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> None:
        """Fill whole buffers, for tests. The kernels append to them."""
        if self.int8:
            self.pool.view(-1)[self._tokens(buffer_rows, slots)] = pack_tokens(rows)
        else:
            self.pool.view(-1, self.row)[self._rows(buffer_rows, self.period, slots)] = rows.to(self.pool.dtype)

    def expand(self, layers, slots):
        decays = self._decays(layers, slots).transpose(1, 2)  # [layers, heads, requests, key_dim]
        dense = torch.empty(*decays.shape[:3], self.value_dim, self.key_dim, device=self.pool.device)
        for size, layer, head in self._members(layers):
            index, decay = self._rows(self.first_rows[layers][layer, head], size, slots), decays[layer, head]
            if size == uneven.DENSE and self.int8:
                packed = self.pool.view(-1, self.row)[self._full_index(layers, layer, head, slots)]
                states = unpack_full(packed.flatten(-2)) * decay[..., None, :]
            elif size == uneven.DENSE:
                states = self._read(index).reshape(*index.shape[:2], self.value_dim, self.key_dim) * decay[..., None, :]
            else:
                stored = self._read(index)
                if self.int8:
                    stored[..., 0, :] = self._read_strongest(index, self.strongest_rows[layers][layer, head], slots)
                states = self._product(stored, decay)
            buffer_rows, marks = self.buffer_rows[layers][layer, head], self.marks[layers][layer]
            dense[layer, head] = states + self._buffered(buffer_rows, slots, decay, marks)
        return dense.transpose(1, 2)

    def compress(self, layers, slots, dense):
        if self.first_cut:
            self.first_cut(self, layers, slots, dense)
        else:
            self.cut(layers, slots, dense)
        slots = slots.long()
        self.decays[layers][:, :, slots] = 1
        self.marks[layers][:, slots] = 0

    def cut(self, layers, slots, dense):
        """`compress` without emptying the buffers, in PyTorch."""
        dense = dense.transpose(1, 2)
        for size, layer, head in self._members(layers):
            states, index = dense[layer, head], self._rows(self.first_rows[layers][layer, head], size, slots)
            if self.int8 and size == uneven.DENSE:
                index = self._full_index(layers, layer, head, slots)
                self.pool.view(-1, self.row)[index] = pack_full(states).unflatten(-1, (-1, self.row))
            elif self.int8:
                factors = _strongest_column_first(*adaptive.factor(states, size, orthonormal=gram_schmidt))
                states = torch.cat(factors, dim=-2).mT
                self._write_int8(index, self.strongest_rows[layers][layer, head], size, slots, states)
            elif size == uneven.DENSE:
                stored = adaptive.round_factors(states.float(), self.pool.dtype).to(self.pool.dtype)
                self.pool.view(-1, self.row)[index] = stored.reshape(*index.shape, self.row)
            elif size == self.key_dim:
                self._write_rows(index, *self._by_coordinate(states))
            else:
                on_values, on_keys = (x[layers][layer, head][:, None] for x in self.weights)
                weighted = states * on_values[..., None] * on_keys[..., None, :]
                left, right = adaptive.factor(weighted, size, orthonormal=gram_schmidt)
                self._write_rows(index, left / on_values[..., None], right / on_keys[..., None])
