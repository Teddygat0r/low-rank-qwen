"""Per-request low-rank states that are only brought back to their rank every few tokens.

`kernels.step` cuts a state back to its rank at every token. Here a token only appends a row to a
buffer next to the state (`append`), and every `period` tokens the whole buffer is folded in
with one cut (`fold`). In between the state is read as `stored state + buffered tokens`, which is
exact. SinkState, FastRebase and SGLang's ReplaySSM buffer in the same way.

The pool is read as rows of `value_dim + key_dim` numbers, and a state is a few rows:

* `columns` rows `left | right` of the stored state `sum left right^T`, or, for a dense state
  (`uneven.DENSE`), its `value_dim * key_dim` numbers in the same space;
* `period` rows `write | key`, one for every token since the last fold.

A fold works on `columns + period` rows, padded to a power of two, and takes about 3 times as long for 32
rows as for 16. So the ranks to choose from depend on the period (`uneven.ranks_for`), unless `-r16` in the name of
the configuration asks for rank 16.

`totals` `[layers, slots, heads, period]` goes with the buffer: the sum of all log forget gates
since the last fold, up to and including each token, and +inf where no token was written. What
is stored counts with weight `exp(last total)` and token j with `exp(last total - totals[j])`, so
a row without a token counts with 0. A program writes only its own token's entry, so
several may work on one state.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from lowrank_qwen import adaptive, uneven
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_adaptive.kernels import DENSE_ROWS, _load_token, _round_randomly, gram_schmidt
from lowrank_qwen.sglang_baselines.kernels import _inverse_cholesky, _matmul
from lowrank_qwen.sglang_states import StateStore

EMPTY = float("inf")  # in `totals`

# In int8 every `SHARED` numbers share a scale. A row of 256 numbers takes `INT8_ROW` bfloat16 numbers of the pool:
# 256 int8 numbers and then 8 scales. A dense state is 64 such rows, with two of its lines in each.
SHARED, INT8_ROW = 32, 136


def pack_int8(x: torch.Tensor) -> torch.Tensor:
    """`[..., 256]` as `[..., INT8_ROW]` bfloat16 numbers, rounded at random but right on average. Or fewer numbers alike."""
    groups = x.float().unflatten(-1, (-1, SHARED))
    # The largest is 126.5 and not 127, as the scale itself is rounded.
    scale = (groups.abs().amax(-1) / 126.5).clamp_min(1e-30).bfloat16()
    noise = torch.rand(groups.shape, generator=adaptive.rounding_generator(x.device), device=x.device)
    numbers = (groups / scale.float()[..., None] + noise).floor().to(torch.int8)
    return torch.cat([numbers.flatten(-2).contiguous().view(torch.bfloat16), scale], dim=-1)


def unpack_int8(rows: torch.Tensor, count: int = 256) -> torch.Tensor:
    """The `count` numbers that `rows` start with, whose scales follow them."""
    words = count // 2
    numbers = rows[..., :words].contiguous().view(torch.int8).float()
    return numbers * rows[..., words : words + count // SHARED].float().repeat_interleave(SHARED, dim=-1)


@triton.jit
def _load_int8(p_rows, start, mask, N: tl.constexpr, M: tl.constexpr):
    """Columns `start` to `start + M` of the packed rows at `p_rows` `[N]`, as float32 `[N, M]`.

    Four numbers at a time, so that a thread loads one scale for them and not four. `start` and `M` are multiples of 4.
    """
    o_word, o_byte = tl.arange(0, M // 4), tl.arange(0, 4)
    words = tl.load(p_rows.to(tl.pointer_type(tl.int32))[:, None] + start // 4 + o_word[None, :], mask=mask, other=0)
    scales = tl.load(p_rows[:, None] + 128 + (start // 4 + o_word[None, :]) // 8, mask=mask, other=0.0)
    numbers = (words[:, :, None] << (24 - 8 * o_byte)[None, None, :]) >> 24
    return tl.reshape(numbers.to(tl.float32) * scales.to(tl.float32)[:, :, None], [N, M])


@triton.jit
def _load_int8_singly(p_rows, columns, mask):
    """The same for any `columns` (broadcast with `p_rows`), with one load of a scale per number.

    For dense states: there Triton moves everything `_load_int8` has loaded between threads (2.5 times slower).
    """
    numbers = tl.load(p_rows.to(tl.pointer_type(tl.int8)) + columns, mask=mask, other=0)
    return numbers.to(tl.float32) * tl.load(p_rows + 128 + columns // 32, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _store_int8(p_rows, columns, x, seed, mask):
    """Pack `x` `[N, 32]`: each of its rows gets one scale. `columns` `[N]` is where it starts in the row at `p_rows` `[N]`."""
    scale = tl.maximum(tl.max(tl.abs(x), axis=1) / 126.5, 1e-30).to(tl.bfloat16)
    noise = (((x.to(tl.int32, bitcast=True) ^ seed) * -1640531535) >> 8) & 0xFFFF
    numbers = tl.floor(x / scale.to(tl.float32)[:, None] + noise.to(tl.float32) / 65536.0)
    p_numbers = p_rows.to(tl.pointer_type(tl.int8)) + columns
    tl.store(p_numbers[:, None] + tl.arange(0, 32)[None, :], numbers.to(tl.int32).to(tl.int8), mask=mask[:, None])
    tl.store(p_rows + 128 + columns // 32, scale, mask=mask)


@triton.jit
def _strongest_first(to_left, to_right, left_gram, KEPT: tl.constexpr):
    """Reflect the kept rows so that the first one holds the strongest direction. `right` must be a basis."""
    o_r = tl.arange(0, KEPT)
    gram = _matmul(_matmul(to_left, left_gram), tl.trans(to_left))
    energy = tl.sum(tl.where(o_r[:, None] == o_r[None, :], gram, 0.0), axis=1)
    strongest = (o_r == tl.argmax(energy, axis=0)).to(tl.float32)
    for _ in range(4):
        strongest = tl.sum(gram * strongest[None, :], axis=1)
        strongest *= 1.0 / tl.sqrt(tl.maximum(tl.sum(strongest * strongest, axis=0), 1e-30))
    at_first = tl.sum(tl.where(o_r == 0, strongest, 0.0), axis=0)
    normal = strongest + tl.where(o_r == 0, tl.where(at_first >= 0, 1.0, -1.0), 0.0)
    normal *= 1.0 / tl.sqrt(tl.sum(normal * normal, axis=0))
    to_left -= 2.0 * normal[:, None] * tl.sum(to_left * normal[:, None], axis=0)[None, :]
    to_right -= 2.0 * normal[:, None] * tl.sum(to_right * normal[:, None], axis=0)[None, :]
    return to_left, to_right


@triton.jit
def _append_kernel(
    mixed,
    a,
    b,
    A_log,
    dt_bias,
    out,
    pool,
    totals,
    slots,
    position,
    heads,
    first_rows,
    ranks,
    scale,
    slot_rows,
    buffer_row,
    strongest_row,
    MEMBERS: tl.constexpr,
    KEY_HEADS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    PERIOD: tl.constexpr,
    DENSE: tl.constexpr,
    ROWS: tl.constexpr,
    CHUNK: tl.constexpr,
    INT8: tl.constexpr,
    INT8_ROW: tl.constexpr,
):
    """One token: read the state, append `write | key`. For `ROWS` of the `V` value rows of a state per program."""
    i_state, i_rows = tl.program_id(0) // (V // ROWS), tl.program_id(0) % (V // ROWS)
    i_request, i_member = i_state // MEMBERS, i_state % MEMBERS
    i_head = tl.load(heads + i_member)
    o_k, o_v, o_c = tl.arange(0, K), i_rows * ROWS + tl.arange(0, ROWS), tl.arange(0, CHUNK)
    p_out = out + (i_request * HEADS + i_head) * V + o_v
    slot = tl.load(slots + i_request).to(tl.int64)
    if slot >= 0:
        query, key, value, decay, beta = _load_token(
            mixed, a, b, A_log, dt_bias, scale, i_request, i_head, o_v, KEY_HEADS, HEADS, K, V
        )
        p_totals = totals + (slot * HEADS + i_head) * PERIOD
        # Only rows of earlier tokens may be read, by a mask: another program of the same state may have
        # stored this token already.
        filled, o_t = tl.load(position), tl.arange(0, 16 if PERIOD == 12 else PERIOD)
        total = tl.load(p_totals + o_t, mask=o_t < filled, other=0.0)
        before = tl.minimum(tl.min(total, axis=0), 0.0)  # totals only fall

        first_row = tl.load(first_rows + i_member) + slot * slot_rows
        if DENSE:
            if INT8:  # two lines per row
                p_lines = pool + (first_row + o_v // 2)[:, None] * INT8_ROW
                stored = _load_int8_singly(p_lines, ((o_v % 2) * K)[:, None] + o_k[None, :], True)
            else:
                stored = tl.load(pool + first_row * (V + K) + o_v[:, None] * K + o_k[None, :]).to(tl.float32)
            at_query, at_key = tl.sum(stored * query[None, :], axis=1), tl.sum(stored * key[None, :], axis=1)
        else:
            at_query, at_key = tl.zeros([ROWS], dtype=tl.float32), tl.zeros([ROWS], dtype=tl.float32)
            if INT8:  # the first row is in bfloat16, in two places
                left_0 = tl.load(pool + first_row * INT8_ROW + o_v).to(tl.float32)
                right_0 = tl.load(pool + (strongest_row + i_head + slot * slot_rows) * INT8_ROW + o_k).to(tl.float32)
                at_query += left_0 * tl.sum(right_0 * query, axis=0)
                at_key += left_0 * tl.sum(right_0 * key, axis=0)
            for start in range(0, tl.load(ranks + i_member), CHUNK):
                if INT8:
                    others = (start + o_c > 0)[:, None]
                    p_rows = pool + (first_row + start + o_c) * INT8_ROW
                    right = _load_int8(p_rows, V, others, CHUNK, K)
                    left = _load_int8(p_rows, i_rows * ROWS, others, CHUNK, ROWS)
                else:
                    p_rows = pool + (first_row + start + o_c)[:, None] * (V + K)
                    right = tl.load(p_rows + V + o_k[None, :]).to(tl.float32)
                    left = tl.load(p_rows + o_v[None, :]).to(tl.float32)
                at_query += tl.sum(left * tl.sum(right * query[None, :], axis=1)[:, None], axis=0)
                at_key += tl.sum(left * tl.sum(right * key[None, :], axis=1)[:, None], axis=0)
        at_query *= tl.exp(before)
        at_key *= tl.exp(before)

        first_token = buffer_row + slot * slot_rows + i_head * PERIOD
        for start in range(0, filled, CHUNK):
            weight = tl.exp(before - tl.load(p_totals + start + o_c, mask=start + o_c < filled, other=float("inf")))
            if INT8:
                written = (start + o_c < filled)[:, None]
                p_rows = pool + (first_token + start + o_c) * INT8_ROW
                if DENSE:
                    right = _load_int8_singly(p_rows[:, None], V + o_k[None, :], written)
                    left = _load_int8_singly(p_rows[:, None], o_v[None, :], written)
                else:
                    right = _load_int8(p_rows, V, written, CHUNK, K)
                    left = _load_int8(p_rows, i_rows * ROWS, written, CHUNK, ROWS)
            else:
                p_rows = pool + (first_token + start + o_c)[:, None] * (V + K)
                right = tl.load(p_rows + V + o_k[None, :]).to(tl.float32)
                left = tl.load(p_rows + o_v[None, :]).to(tl.float32)
            at_query += tl.sum(left * (weight * tl.sum(right * query[None, :], axis=1))[:, None], axis=0)
            at_key += tl.sum(left * (weight * tl.sum(right * key[None, :], axis=1))[:, None], axis=0)

        # The delta rule S <- decay S + write key^T, with write = beta (value - decay S key).
        write = beta * (value - decay * at_key)
        output = decay * at_query + write * tl.sum(key * query)
        tl.store(p_out, output.to(out.dtype.element_ty))
        if INT8:
            p_row = pool + (first_token + filled) * INT8_ROW
            o_left, o_right = tl.arange(0, ROWS // 32), tl.arange(0, K // 32)
            values = tl.reshape(write, [ROWS // 32, 32])
            _store_int8(p_row + 0 * o_left, i_rows * ROWS + o_left * 32, values, 0, o_left >= 0)
            if i_rows == 0:
                _store_int8(p_row + 0 * o_right, V + o_right * 32, tl.reshape(key, [K // 32, 32]), 0, o_right >= 0)
        else:
            p_row = pool + (first_token + filled) * (V + K)
            tl.store(p_row + o_v, write.to(pool.dtype.element_ty))
            if i_rows == 0:
                tl.store(p_row + V + o_k, key.to(pool.dtype.element_ty))
        if i_rows == 0:
            tl.store(p_totals + filled, before + tl.log(tl.maximum(decay, 1e-30)))
    else:
        tl.store(p_out, tl.zeros([ROWS], dtype=out.dtype.element_ty))


@triton.jit
def _weights(p_totals, o_n, is_new):
    """How much the stored state counts, and each of its tokens (0 where there is none)."""
    total = tl.load(p_totals + o_n, mask=is_new, other=float("inf"))
    last = tl.minimum(tl.min(total, axis=0), 0.0)
    return tl.exp(last), tl.exp(last - total)


@triton.jit
def _drop_weakest(
    left_gram, right_gram, used, R: tl.constexpr, PERIOD: tl.constexpr, N: tl.constexpr, KEPT: tl.constexpr
):
    """`to_left, to_right` `[KEPT, N]`: the rows that keep the most of the state (almost).

    ReBasis's rule: find the weakest direction, reflect it out, and again for every row too many.
    """
    o_n = tl.arange(0, N)
    # Rows that hold the same state, `new_left = to_left @ left` and `new_right = to_right @ right`, with the
    # rows of `new_right` at right angles and of unit length. No rounding error of the stored rows matters
    # here: their overlaps are measured, whatever they are.
    diagonal = o_n[:, None] == o_n[None, :]
    ridge = 1.1920929e-06  # `adaptive.negligible`
    triangle, to_right = _inverse_cholesky(right_gram + tl.where(diagonal, ridge, 0.0), N)
    to_left = tl.trans(triangle)
    gram = _matmul(to_left, _matmul(left_gram, triangle))
    size = tl.sum(tl.where(diagonal, gram, 0.0), axis=0)
    size += tl.sum(tl.where(diagonal, left_gram, 0.0), axis=0)  # what rounding errors are relative to
    gram = gram * (1.0 / tl.maximum(tl.sum(size, axis=0), 1e-30))

    # The inverse by sweeping, as in `kernels._mirror_of_weakest`.
    inverse = gram + tl.where(diagonal & used[None, :], ridge, 0.0)
    for j in range(R + PERIOD):
        is_j = o_n == j
        row = tl.sum(tl.where(is_j[:, None], inverse, 0.0), axis=0)
        pivot = tl.maximum(tl.sum(tl.where(is_j, row, 0.0), axis=0), 0.1 * ridge)
        row = tl.where(is_j, -1.0, row)
        inverse = tl.where(is_j[:, None] | is_j[None, :], 0.0, inverse) - row[:, None] * (row / pivot)[None, :]
    inverse = -inverse

    # Turn the weakest direction into the last row, drop it, and go on with the rest.
    for dropped in range(PERIOD):
        is_last = o_n == R + PERIOD - 1 - dropped
        weakest = (o_n == tl.argmax(tl.sum(tl.where(diagonal, inverse, 0.0), axis=1), axis=0)).to(tl.float32)
        for _ in range(3):
            weakest = tl.sum(inverse * weakest[None, :], axis=1)
            weakest *= 1.0 / tl.sqrt(tl.sum(weakest * weakest, axis=0))
        at_last = tl.sum(tl.where(is_last, weakest, 0.0), axis=0)
        normal = weakest + tl.where(is_last, tl.where(at_last >= 0, 1.0, -1.0), 0.0)
        normal *= 1.0 / tl.sqrt(tl.sum(normal * normal, axis=0))
        image = tl.sum(inverse * normal[None, :], axis=1)
        image -= normal * tl.sum(image * normal, axis=0)
        inverse -= 2.0 * (normal[:, None] * image[None, :] + image[:, None] * normal[None, :])
        inverse = tl.where(is_last[:, None] | is_last[None, :], 0.0, inverse)
        to_left -= 2.0 * normal[:, None] * tl.sum(to_left * normal[:, None], axis=0)[None, :]
        to_right -= 2.0 * normal[:, None] * tl.sum(to_right * normal[:, None], axis=0)[None, :]

    # The first R rows are what is kept.
    first = (tl.arange(0, N // KEPT) == 0)[:, None, None]
    to_left = tl.sum(tl.where(first, tl.reshape(to_left, [N // KEPT, KEPT, N]), 0.0), axis=0)
    to_right = tl.sum(tl.where(first, tl.reshape(to_right, [N // KEPT, KEPT, N]), 0.0), axis=0)
    return to_left, to_right


@triton.jit
def _turn_towards_new(left_gram, right_gram, R: tl.constexpr, N: tl.constexpr, KEPT: tl.constexpr):
    """`to_left, to_right` `[KEPT, N]`: FastRebase's update (arXiv 2612.28739, Algorithm 1).

    The first `R` rows of `left` are the basis W of the last fold. One step of subspace iteration, with the paper's
    `loading`, turns it towards the new tokens: `W <- orthonormal rows of (M_par M_par^T + loading)^-1 (M_par M^T +
    loading W)` with the state `M = left^T right` and `M_par = W M`, and the state is projected on it.
    """
    o_n, o_r = tl.arange(0, N), tl.arange(0, KEPT)
    diagonal, is_kept = o_r[:, None] == o_r[None, :], o_r < R
    first = (tl.arange(0, N // KEPT) == 0)[:, None, None]
    overlap = tl.sum(tl.where(first, tl.reshape(left_gram, [N // KEPT, KEPT, N]), 0.0), axis=0)  # W left^T
    overlap = tl.where(is_kept[:, None], overlap, 0.0)
    along = _matmul(overlap, right_gram)  # M_par M^T = along @ left
    energy = _matmul(along, tl.trans(overlap))  # M_par M_par^T
    trace = tl.sum(tl.sum(tl.where(diagonal, energy, 0.0), axis=0), axis=0)
    loading = 1e-4 * tl.maximum(trace / R, 1.0)
    _, inverse = _inverse_cholesky(energy + tl.where(diagonal, loading, 0.0), KEPT)
    along += tl.where(is_kept[:, None] & (o_r[:, None] == o_n[None, :]), loading, 0.0)
    turned = _matmul(tl.trans(inverse), _matmul(inverse, along))
    lengths = _matmul(_matmul(turned, left_gram), tl.trans(turned))
    _, inverse = _inverse_cholesky(lengths + tl.where(diagonal, tl.where(is_kept, 1e-6, 1.0), 0.0), KEPT)
    to_left = _matmul(inverse, turned)
    return to_left, _matmul(to_left, left_gram)


@triton.jit
def _load_strip(pool, p_first, rows, start, o_strip, present, N: tl.constexpr, M: tl.constexpr, INT8_ROW: tl.constexpr):
    """Columns `start + o_strip` of the packed `rows`, all under one scale; row 0 comes from `p_first`."""
    is_first = (tl.arange(0, N) == 0)[:, None]
    others = _load_int8(pool + rows * INT8_ROW, start, present & ~is_first, N, M)
    first = tl.load(p_first + start + o_strip[None, :] + 0 * rows[:, None], mask=is_first, other=0.0).to(tl.float32)
    return others + first


@triton.jit
def _store_rows(p_rows, x, seed, mask, BF16: tl.constexpr):
    if BF16:
        tl.store(p_rows, _round_randomly(x, seed), mask=mask[:, None])
    else:
        tl.store(p_rows, x, mask=mask[:, None])


@triton.jit
def _fold_kernel(
    pool,
    totals,
    slots,
    states,
    first_rows,
    buffer_rows,
    strongest_rows,
    n_slots,
    slot_rows,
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
    REBASE: tl.constexpr,
    INT8: tl.constexpr,
    INT8_ROW: tl.constexpr,
):
    """Cut `R + PERIOD` rows back to `R`.

    All the work is on matrices of the size of the number of rows: which rows to keep only depends on the
    overlaps of the rows, `left left^T` and `right right^T`.
    """
    i_member, i_slot = tl.program_id(0) // n_slots, tl.program_id(0) % n_slots
    slot = tl.load(slots + i_slot).to(tl.int64)
    state = tl.load(states + i_member)  # in `totals`, for slot 0
    o_n = tl.arange(0, N)
    is_stored, is_new, used = o_n < R, (o_n >= R) & (o_n < R + PERIOD), o_n < R + PERIOD
    p_totals = totals + (state + slot * HEADS) * PERIOD
    stored_weight, new_weight = _weights(p_totals - R, o_n, is_new)
    weight = tl.where(is_stored, stored_weight, new_weight)
    first_row = tl.load(first_rows + i_member) + slot * slot_rows
    buffer_row = tl.load(buffer_rows + i_member) + slot * slot_rows
    rows = tl.where(is_stored, first_row + o_n, buffer_row + (o_n - R))
    present = (is_stored | (is_new & (weight > 0)))[:, None]
    # Where the first row is, which int8 keeps in bfloat16: its left half in its own place, the right half elsewhere.
    p_left_0 = pool + first_row * INT8_ROW
    p_right_0 = pool + (tl.load(strongest_rows + i_member) + slot * slot_rows) * INT8_ROW - V
    if not INT8:
        p_rows = pool + rows[:, None] * (V + K)
    # The state is `sum_n weight_n left_n right_n^T`. The weights go to the side that is no basis: a basis must
    # survive a token that wipes the state out.
    ones = tl.where(o_n >= 0, 1.0, 0.0)
    left_weight = ones if REBASE else weight
    right_weight = weight if REBASE else ones

    # In strips: a thread needs whole rows for its share of a matrix product, which 128 columns at once make too
    # long for its registers (4 times slower at N = 32, 2 times at N = 16).
    left_gram, right_gram = tl.zeros([N, N], dtype=tl.float32), tl.zeros([N, N], dtype=tl.float32)
    o_strip = tl.arange(0, STRIP)
    for start in range(0, V, STRIP):
        if INT8:
            strip = _load_strip(pool, p_left_0, rows, start, o_strip, present, N, STRIP, INT8_ROW)
        else:
            strip = tl.load(p_rows + start + o_strip[None, :], mask=present, other=0.0).to(tl.float32)
        left_gram += _matmul(strip, tl.trans(strip))
    for start in range(V, V + K, STRIP):
        if INT8:
            strip = _load_strip(pool, p_right_0, rows, start, o_strip, present, N, STRIP, INT8_ROW)
        else:
            strip = tl.load(p_rows + start + o_strip[None, :], mask=present, other=0.0).to(tl.float32)
        right_gram += _matmul(strip, tl.trans(strip))
    left_gram *= left_weight[:, None] * left_weight[None, :]
    right_gram *= right_weight[:, None] * right_weight[None, :]

    if REBASE:
        to_left, to_right = _turn_towards_new(left_gram, right_gram, R, N, KEPT)
    else:
        to_left, to_right = _drop_weakest(left_gram, right_gram, used, R, PERIOD, N, KEPT)
    if INT8:
        to_left, to_right = _strongest_first(to_left, to_right, left_gram, KEPT)
    to_left, to_right = to_left * left_weight[None, :], to_right * right_weight[None, :]

    o_r = tl.arange(0, KEPT)
    is_kept = o_r < R
    seed = tl.sum(weight, axis=0).to(tl.int32, bitcast=True)
    o_out = tl.arange(0, OUT)
    for start in range(0, V, OUT):
        if INT8:
            old = _load_strip(pool, p_left_0, rows, start, o_out, present, N, OUT, INT8_ROW)
        else:
            old = tl.load(p_rows + start + o_out[None, :], mask=present, other=0.0).to(tl.float32)
        new = _matmul(to_left, old)
        tl.debug_barrier()  # some of the rows just read are overwritten here
        if INT8:
            tl.store(
                p_left_0 + start + o_out, _round_randomly(tl.sum(tl.where(o_r[:, None] == 0, new, 0.0), axis=0), seed)
            )
            _store_int8(pool + (first_row + o_r) * INT8_ROW, start + 0 * o_r, new, seed, is_kept & (o_r > 0))
        else:
            _store_rows(pool + (first_row + o_r)[:, None] * (V + K) + start + o_out[None, :], new, seed, is_kept, BF16)
    for start in range(V, V + K, OUT):
        if INT8:
            old = _load_strip(pool, p_right_0, rows, start, o_out, present, N, OUT, INT8_ROW)
        else:
            old = tl.load(p_rows + start + o_out[None, :], mask=present, other=0.0).to(tl.float32)
        new = _matmul(to_right, old)
        tl.debug_barrier()
        if INT8:
            tl.store(
                p_right_0 + start + o_out, _round_randomly(tl.sum(tl.where(o_r[:, None] == 0, new, 0.0), axis=0), seed)
            )
            _store_int8(pool + (first_row + o_r) * INT8_ROW, start + 0 * o_r, new, seed, is_kept & (o_r > 0))
        else:
            _store_rows(pool + (first_row + o_r)[:, None] * (V + K) + start + o_out[None, :], new, seed, is_kept, BF16)


@triton.jit
def _fold_dense_kernel(
    pool,
    totals,
    slots,
    states,
    first_rows,
    buffer_rows,
    strongest_rows,
    n_slots,
    slot_rows,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    PERIOD: tl.constexpr,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    BF16: tl.constexpr,
    INT8: tl.constexpr,
    INT8_ROW: tl.constexpr,
):
    i_state, i_rows = tl.program_id(0) // (V // ROWS), tl.program_id(0) % (V // ROWS)
    i_member, i_slot = i_state // n_slots, i_state % n_slots
    slot = tl.load(slots + i_slot).to(tl.int64)
    state = tl.load(states + i_member)
    o_n, o_k, o_v = tl.arange(0, N), tl.arange(0, K), i_rows * ROWS + tl.arange(0, ROWS)
    is_token = o_n < PERIOD
    stored_weight, new_weight = _weights(totals + (state + slot * HEADS) * PERIOD, o_n, is_token)
    rows, present = tl.load(buffer_rows + i_member) + slot * slot_rows + o_n, is_token[:, None]
    first_row, seed = tl.load(first_rows + i_member) + slot * slot_rows, tl.sum(new_weight, axis=0)
    seed = seed.to(tl.int32, bitcast=True)
    if INT8:
        p_rows, written = pool + rows * INT8_ROW, present & (new_weight[:, None] > 0)
        left = _load_int8(p_rows, i_rows * ROWS, written, N, ROWS) * new_weight[:, None]
        right = _load_int8(p_rows, V, written, N, K)
        stored = _load_int8(pool + (first_row + o_v // 2) * INT8_ROW, ((o_v % 2) * K)[:, None], True, ROWS, K)
        stored = stored * stored_weight + _matmul(tl.trans(left), right)
        tl.debug_barrier()  # the scales are shared between threads
        o_group = tl.arange(0, ROWS * K // 32)
        line, group = i_rows * ROWS + o_group // (K // 32), o_group % (K // 32)
        p_line = pool + (first_row + line // 2) * INT8_ROW
        groups = tl.reshape(stored, [ROWS * K // 32, 32])
        _store_int8(p_line, (line % 2) * K + group * 32, groups, seed, o_group >= 0)
    else:
        p_rows = pool + rows[:, None] * (V + K)
        left = tl.load(p_rows + o_v[None, :], mask=present, other=0.0).to(tl.float32) * new_weight[:, None]
        right = tl.load(p_rows + V + o_k[None, :], mask=present, other=0.0).to(tl.float32)
        p_stored = pool + first_row * (V + K) + o_v[:, None] * K + o_k[None, :]
        stored = tl.load(p_stored).to(tl.float32) * stored_weight + _matmul(tl.trans(left), right)
        if BF16:
            tl.store(p_stored, _round_randomly(stored, seed))
        else:
            tl.store(p_stored, stored)


# 4 is the most that divides every rank. One warp (32 threads) per program lets the GPU hold the most programs.
CHUNK, APPEND_WARPS = 4, 1
FOLD_WARPS = {}  # by the number of rows


def _eigenvectors(overlaps: torch.Tensor) -> torch.Tensor:
    """The eigenvectors of small symmetric matrices as columns, the largest eigenvalue first.

    The GPU's solver now and then gives up on a matrix, which would take the whole server down. The CPU's does not.
    """
    try:
        directions = torch.linalg.eigh(overlaps)[1]
    except torch.linalg.LinAlgError as error:
        if not overlaps.isfinite().all():
            raise
        logging.getLogger(__name__).warning("first cut on the CPU: %s", error)
        directions = torch.linalg.eigh(overlaps.cpu())[1].to(overlaps.device)
    return directions.flip(-1)


def _strongest_column_first(left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The same state from factors whose columns are its own directions, the strongest first. `right` must be a basis."""
    turn = _eigenvectors(left.float().mT @ left.float())
    return left.float() @ turn, right.float() @ turn


def _with_full_basis(states: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Factors whose `left` is an orthonormal basis, complete even where a state needs fewer directions.

    FastRebase can only turn stored directions, so one that is zero would stay zero.
    """
    left = adaptive.factor(states.mT, rank, orthonormal=gram_schmidt)[1]
    random = torch.randn(left.shape[-2:], generator=torch.Generator().manual_seed(0)).to(left)
    left = gram_schmidt(torch.where(left.norm(dim=-2, keepdim=True) < 0.5, random, left).contiguous())
    return left, states.mT @ left


class DelayedStore(StateStore):
    """`columns` `[layers, heads]` says how much each state gets: a rank (a multiple of 4), or `uneven.DENSE`.

    `pool` is `[layers, slots, ...]` with room for `columns.mean() + period` rows per state. All requests
    share one schedule. The buffer of one that joins halfway starts with empty rows.

    `rule` is how a fold chooses what to keep: `weakest` drops the weakest directions, `fastrebase` turns the
    stored ones towards the new tokens by one step of FastRebase.
    """

    def __init__(
        self,
        pool: torch.Tensor,
        key_heads: int,
        value_dim: int,
        key_dim: int,
        columns,
        period: int,
        rule="weakest",
        int8=False,
    ):
        super().__init__(pool, key_heads)
        assert rule in ("weakest", "fastrebase"), rule
        self.rule, self.int8 = rule, int8
        assert not int8 or (pool.dtype == torch.bfloat16 and rule == "weakest" and period <= 12)
        assert value_dim * key_dim == uneven.DENSE * (value_dim + key_dim) and value_dim == key_dim
        assert period in (4, 8, 12, 16), period
        self.value_dim, self.key_dim, self.columns, self.period = value_dim, key_dim, columns.cpu(), period
        (layers, slots), heads, device = pool.shape[:2], columns.shape[1], pool.device
        self.heads, self.row = heads, INT8_ROW if int8 else value_dim + key_dim
        self.slot_rows = pool[0, 0].numel() // self.row
        # Per layer and slot: the stored rows, in int8 a row per state for its strongest direction, and the buffers.
        of_buffer, beside = self.rows_of_buffer(period, int8), self.rows_beside(self.columns, int8)
        buffers = self.slot_rows - heads * of_buffer
        places, places_beside = uneven.places(self.columns, buffers - beside), self.places_beside(self.columns, int8)
        # The first row of every state and of its buffer in slot 0, `[layers, heads]`.
        self.first_rows = (places[..., 0] * slots * self.slot_rows + places[..., 1]).to(device)
        self.layer_buffers = [layer * slots * self.slot_rows + buffers for layer in range(layers)]
        self.buffer_rows = torch.tensor(self.layer_buffers, device=device)[:, None] + torch.arange(
            0, heads * of_buffer, of_buffer, device=device
        )
        rows_beside = places_beside[..., 0] * slots * self.slot_rows + buffers - beside + places_beside[..., 1]
        self.strongest_rows = rows_beside.to(device)
        self.states = torch.arange(layers, device=device)[:, None] * slots * heads + torch.arange(heads, device=device)
        self.totals = torch.full((layers, slots, heads, period), EMPTY, device=device)
        self.members = {}  # see `_members`
        self.steps = 0
        self.position = torch.zeros(1, dtype=torch.int32, device=device)  # also read inside CUDA graphs

        dense = self.columns == uneven.DENSE
        self.append_groups = [
            [
                (kind, *self._table(layer, mask[layer]))
                for kind, mask in ((False, ~dense), (True, dense))
                if mask[layer].any()
            ]
            for layer in range(layers)
        ]
        tables = (self.states, self.first_rows, self.buffer_rows, self.strongest_rows)
        self.fold_groups = [
            (size, *(x[(self.columns == size).to(device)] for x in tables)) for size in self.columns.unique().tolist()
        ]
        self.first_cut = None  # the kernel for prompts in plain CUDA, if any are turned on and it can write these states
        if cuda.ENABLED:
            from lowrank_qwen.sglang_adaptive.cuda import first_cut

            self.first_cut = first_cut.first_cut if first_cut.can_cut(self) else None

    @staticmethod
    def rows_of_buffer(period: int, int8: bool) -> int:
        """How many rows of the pool the buffer of a state takes."""
        return period

    @staticmethod
    def rows_beside(columns: torch.Tensor, int8: bool) -> int:
        """How many rows a layer has, per slot, for what its states `[layers, heads]` keep apart from the others."""
        return columns.shape[1] if int8 else 0

    @classmethod
    def places_beside(cls, columns: torch.Tensor, int8: bool) -> torch.Tensor:
        """Where they are, as `uneven.places` returns it."""
        return torch.stack(torch.meshgrid(*map(torch.arange, columns.shape), indexing="ij"), dim=-1)

    def _table(self, layer: int, mask: torch.Tensor):
        heads = mask.nonzero()[:, 0].to(self.pool.device)
        ranks = self.columns[layer].to(self.pool.device)[heads]
        return heads.int(), self.first_rows[layer][heads], ranks.int()

    def reset(self, slots):
        self.totals[:, slots.long()] = EMPTY

    def before_decode(self):
        self.position.fill_(self.steps % self.period)

    def after_decode(self, slots):
        self.steps += 1
        if self.common_pass is not None and self.common_pass % self.period == 0:
            # All GPUs write back after the same pass, or each would wait for the others' write-backs. After a pass over
            # prompts that comes before the buffer is full: leave the rest of it empty.
            self.steps = -(-self.steps // self.period) * self.period
        if self.steps % self.period == 0:
            self.fold(slots)

    def decode(self, layer, mixed, a, b, A_log, dt_bias, slots, out):
        if "decode" in cuda.ENABLED:
            from lowrank_qwen.sglang_adaptive.cuda.decode import decode

            return decode(self, layer, mixed, a, b, A_log, dt_bias, slots, out)
        self.append(layer, self.append_groups[layer], mixed, a, b, A_log, dt_bias, slots, out)

    def append(self, layer, groups, mixed, a, b, A_log, dt_bias, slots, out):
        """`decode` for the heads in `groups`, some of `append_groups[layer]`."""
        requests, heads, value_dim = out.shape
        assert mixed.is_contiguous() and a.is_contiguous() and b.is_contiguous()
        for dense, members, first_rows, ranks in groups:
            # In int8 a program holds all values that share a scale, on two warps to keep its registers.
            rows = (SHARED if self.int8 else DENSE_ROWS) if dense else value_dim
            _append_kernel[(requests * len(members) * (value_dim // rows),)](
                *(mixed, a, b, A_log, dt_bias, out, self.pool, self.totals[layer], slots, self.position),
                *(members, first_rows, ranks, self.key_dim**-0.5, self.slot_rows, self.layer_buffers[layer]),
                self.layer_buffers[layer] - self.heads,
                MEMBERS=len(members),
                KEY_HEADS=self.key_heads,
                HEADS=heads,
                K=self.key_dim,
                V=value_dim,
                PERIOD=self.period,
                DENSE=dense,
                ROWS=rows,
                CHUNK=CHUNK,
                INT8=self.int8,
                INT8_ROW=INT8_ROW,
                num_warps=2 if dense and self.int8 else APPEND_WARPS,
            )

    def fold(self, slots: torch.Tensor) -> None:
        """Fold the buffers of the requests in `slots` into their states, in all layers."""
        self.write_back(slots)
        self.reset(slots)

    def write_back(self, slots: torch.Tensor) -> None:
        """`fold` without emptying the buffers."""
        if "fold" in cuda.ENABLED:
            from lowrank_qwen.sglang_adaptive.cuda.fold import fold

            fold(self, slots)
        else:
            for group in self.fold_groups:
                self.fold_group(group, slots)

    def fold_group(self, group, slots: torch.Tensor) -> None:
        """Fold the states of one size, a member of `fold_groups`."""
        size, *table = group
        sizes = dict(HEADS=self.heads, K=self.key_dim, V=self.value_dim, PERIOD=self.period)
        sizes |= dict(BF16=self.pool.dtype == torch.bfloat16, INT8=self.int8, INT8_ROW=INT8_ROW)
        inputs = (self.pool, self.totals, slots, *table, len(slots), self.slot_rows)
        programs = len(table[0]) * len(slots)
        if size == uneven.DENSE:
            programs *= self.value_dim // DENSE_ROWS
            rows = 1 << (max(self.period, 8) - 1).bit_length()  # 8 is the least that Triton multiplies
            _fold_dense_kernel[(programs,)](*inputs, **sizes, N=rows, ROWS=DENSE_ROWS, num_warps=1)
        else:
            rebase = self.rule == "fastrebase"
            rows = 1 << (size + self.period - 1).bit_length()
            kept = 1 << (max(size, 8 if rebase else 4) - 1).bit_length()
            # In int8 the 32 columns that share a scale are made at once, though that is slow for 32 rows.
            out = 32 if rows <= 16 or self.int8 else 16
            sizes |= dict(R=size, N=rows, KEPT=kept, STRIP=8, OUT=out, REBASE=rebase)
            _fold_kernel[(programs,)](*inputs, **sizes, num_warps=FOLD_WARPS.get(rows, 1))

    def _rows(self, first_rows: torch.Tensor, count: int, slots: torch.Tensor) -> torch.Tensor:
        """Indices `[states, requests, count]` of rows in `pool` taken as `[rows, value_dim + key_dim]`."""
        rows = first_rows[:, None] + slots.long() * self.slot_rows
        return rows[..., None] + torch.arange(count, device=rows.device)

    def _members(self, layers: slice) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        """For every size of state in `layers`: it, and which layers (from the start of `layers`) and heads have it."""
        key = layers.start, layers.stop
        if key not in self.members:  # copying them to the GPU waits for all its work, so only once
            columns = self.columns[layers]
            places = {size: (columns == size).nonzero(as_tuple=True) for size in columns.unique().tolist()}
            self.members[key] = [(size, *(x.to(self.pool.device) for x in where)) for size, where in places.items()]
        return self.members[key]

    def _read(self, index: torch.Tensor) -> torch.Tensor:
        """The rows `index`, `[*index.shape, value_dim + key_dim]`."""
        rows = self.pool.view(-1, self.row)[index]
        return unpack_int8(rows) if self.int8 else rows.float()

    def _read_strongest(self, index: torch.Tensor, strongest_rows: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """The first of the rows `index` of low-rank states in int8, which is in bfloat16 and in two places."""
        strongest = self._rows(strongest_rows, 1, slots)[..., 0]
        halves = [self.pool.view(-1, self.row)[i][..., : self.key_dim] for i in (index[..., 0], strongest)]
        return torch.cat(halves, dim=-1).float()

    def expand(self, layers, slots):
        totals = self.totals[layers][:, slots.long()]  # [layers, requests, heads, period]
        last = totals.amin(-1, keepdim=True).clamp_max(0)
        dense = torch.empty(*totals.shape[:3], self.value_dim, self.key_dim, device=self.pool.device)
        for size, layer, head in self._members(layers):
            index = self._rows(self.first_rows[layers][layer, head], size, slots)
            stored = self._read(index)
            if size == uneven.DENSE:
                states = stored.reshape(*stored.shape[:2], self.value_dim, self.key_dim)
            else:
                if self.int8:
                    stored[..., 0, :] = self._read_strongest(index, self.strongest_rows[layers][layer, head], slots)
                states = stored[..., : self.value_dim].mT @ stored[..., self.value_dim :]
            dense[layer, :, head] = states * last[layer, :, head].exp()[..., None]
        buffers = self._rows(self.buffer_rows[layers].flatten(), self.period, slots)  # [states, requests, period]
        weights = (last - totals).exp()[..., None]
        tokens = self._read(buffers.unflatten(0, (-1, self.heads)).transpose(1, 2)).where(weights > 0, 0.0)
        left, right = tokens[..., : self.value_dim] * weights, tokens[..., self.value_dim :]
        dense.flatten(0, 2).baddbmm_(left.flatten(0, 2).mT, right.flatten(0, 2))
        return dense

    def compress(self, layers, slots, dense):
        if self.first_cut:
            self.first_cut(self, layers, slots, dense)
        else:
            self.cut(layers, slots, dense)
        self.totals[layers, slots.long()] = EMPTY

    def cut(self, layers, slots, dense):
        """`compress` without emptying the buffers, in PyTorch."""
        dense = dense.transpose(1, 2)
        for size, layer, head in self._members(layers):
            states = dense[layer, head]
            if size != uneven.DENSE:
                if self.rule == "fastrebase":
                    left, right = _with_full_basis(states, size)
                else:
                    left, right = adaptive.factor(states, size, orthonormal=gram_schmidt)
                if self.int8:
                    left, right = _strongest_column_first(left, right)
                states = torch.cat([left, right], dim=-2).mT
            index = self._rows(self.first_rows[layers][layer, head], size, slots)
            if self.int8:
                self._write_int8(index, self.strongest_rows[layers][layer, head], size, slots, states)
                continue
            stored = adaptive.round_factors(states.float(), self.pool.dtype).to(self.pool.dtype)
            self.pool.view(-1, self.row)[index] = stored.reshape(*index.shape, self.row)

    def _write_int8(self, index, strongest_rows, size, slots, states):
        """Store `states` in the rows `index`: factors with the strongest direction in the first row, or full states."""
        rows, states = self.pool.view(-1, self.row), states.reshape(*index.shape, self.value_dim + self.key_dim)
        rows[index] = pack_int8(states)
        if size != uneven.DENSE:
            first = adaptive.round_factors(states[..., 0, :].float(), torch.bfloat16).bfloat16()
            strongest = self._rows(strongest_rows, 1, slots)[..., 0]
            for place, half in zip((index[..., 0], strongest), first.split(self.key_dim, dim=-1), strict=True):
                rows[place] = F.pad(half, (0, self.row - self.key_dim))
