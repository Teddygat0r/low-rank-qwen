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
rows as for 16. So the ranks to choose from depend on the period (`uneven.ranks_for`).

`totals` `[layers, slots, heads, period]` goes with the buffer: the sum of all log forget gates
since the last fold, up to and including each token, and +inf where no token was written. What
is stored counts with weight `exp(last total)` and token j with `exp(last total - totals[j])`, so
a row without a token counts with 0. A program writes only its own token's entry, so
several may work on one state.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from lowrank_qwen import adaptive, uneven
from lowrank_qwen.sglang_adaptive.kernels import DENSE_ROWS, _load_token, _round_randomly, gram_schmidt
from lowrank_qwen.sglang_baselines.kernels import _inverse_cholesky, _matmul
from lowrank_qwen.sglang_states import StateStore

EMPTY = float("inf")  # in `totals`
# Experiment: round these parts to int8 (`stored` directions, `dense` states, `buffer`), but still keep them in bfloat16.
INT8_ENV = "LOWRANK_QWEN_INT8"
SHARED = 32  # numbers that share a scale


def round_int8(x: torch.Tensor) -> torch.Tensor:
    """`x` as it reads back from int8 with one scale per `SHARED` numbers, rounded at random but right on average."""
    groups = x.unflatten(-1, (-1, SHARED))
    scale = groups.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
    return ((groups / scale + torch.rand_like(groups)).floor() * scale).flatten(-2)


@triton.jit
def _round_int8(x, seed, ROWS: tl.constexpr, COLUMNS: tl.constexpr, SHARED: tl.constexpr):
    """`round_int8` for `[ROWS, COLUMNS]`."""
    groups = tl.reshape(x, [ROWS * COLUMNS // SHARED, SHARED])
    scale = tl.maximum(tl.max(tl.abs(groups), axis=1), 1e-30)[:, None] / 127.0
    noise = (((groups.to(tl.int32, bitcast=True) ^ seed) * -1640531535) >> 8) & 0xFFFF
    return tl.reshape(tl.floor(groups / scale + noise.to(tl.float32) / 65536.0) * scale, [ROWS, COLUMNS])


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
        filled, o_t = tl.load(position), tl.arange(0, PERIOD)
        total = tl.load(p_totals + o_t, mask=o_t < filled, other=0.0)
        before = tl.minimum(tl.min(total, axis=0), 0.0)  # totals only fall

        first_row = tl.load(first_rows + i_member) + slot * slot_rows
        if DENSE:
            stored = tl.load(pool + first_row * (V + K) + o_v[:, None] * K + o_k[None, :]).to(tl.float32)
            at_query, at_key = tl.sum(stored * query[None, :], axis=1), tl.sum(stored * key[None, :], axis=1)
        else:
            at_query, at_key = tl.zeros([ROWS], dtype=tl.float32), tl.zeros([ROWS], dtype=tl.float32)
            for start in range(0, tl.load(ranks + i_member), CHUNK):
                p_rows = pool + (first_row + start + o_c)[:, None] * (V + K)
                right = tl.load(p_rows + V + o_k[None, :]).to(tl.float32)
                left = tl.load(p_rows + o_v[None, :]).to(tl.float32)
                at_query += tl.sum(left * tl.sum(right * query[None, :], axis=1)[:, None], axis=0)
                at_key += tl.sum(left * tl.sum(right * key[None, :], axis=1)[:, None], axis=0)
        at_query *= tl.exp(before)
        at_key *= tl.exp(before)

        p_buffer = pool + (buffer_row + slot * slot_rows + i_head * PERIOD) * (V + K)
        for start in range(0, filled, CHUNK):
            p_rows = p_buffer + (start + o_c)[:, None] * (V + K)
            weight = tl.exp(before - tl.load(p_totals + start + o_c, mask=start + o_c < filled, other=float("inf")))
            right = tl.load(p_rows + V + o_k[None, :]).to(tl.float32)
            left = tl.load(p_rows + o_v[None, :]).to(tl.float32)
            at_query += tl.sum(left * (weight * tl.sum(right * query[None, :], axis=1))[:, None], axis=0)
            at_key += tl.sum(left * (weight * tl.sum(right * key[None, :], axis=1))[:, None], axis=0)

        # The delta rule S <- decay S + write key^T, with write = beta (value - decay S key).
        write = beta * (value - decay * at_key)
        output = decay * at_query + write * tl.sum(key * query)
        tl.store(p_out, output.to(out.dtype.element_ty))
        p_row = p_buffer + filled * (V + K)
        if INT8:
            write = tl.reshape(_round_int8(tl.reshape(write, [1, ROWS]), 0, 1, ROWS, min(ROWS, 32)), [ROWS])
            key = tl.reshape(_round_int8(tl.reshape(key, [1, K]), 0, 1, K, 32), [K])
        tl.store(p_row + o_v, write.to(pool.dtype.element_ty))
        if i_rows == 0:
            tl.store(p_row + V + o_k, key.to(pool.dtype.element_ty))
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
def _fold_kernel(
    pool,
    totals,
    slots,
    states,
    first_rows,
    buffer_rows,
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
    p_rows = pool + tl.where(is_stored, first_row + o_n, buffer_row + (o_n - R))[:, None] * (V + K)
    present = (is_stored | (is_new & (weight > 0)))[:, None]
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
        strip = tl.load(p_rows + start + o_strip[None, :], mask=present, other=0.0).to(tl.float32)
        left_gram += _matmul(strip, tl.trans(strip))
    for start in range(V, V + K, STRIP):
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

    is_kept = (tl.arange(0, KEPT) < R)[:, None]
    p_kept = pool + (first_row + tl.arange(0, KEPT))[:, None] * (V + K)
    seed = tl.sum(weight, axis=0).to(tl.int32, bitcast=True)
    o_out = tl.arange(0, OUT)[None, :]
    for start in range(0, V, OUT):
        old = tl.load(p_rows + start + o_out, mask=present, other=0.0).to(tl.float32)
        new = _matmul(to_left, old)
        tl.debug_barrier()  # some of the rows just read are overwritten here
        if INT8:
            new = tl.where((tl.arange(0, KEPT) == 0)[:, None], new, _round_int8(new, seed, KEPT, OUT, OUT))
        if BF16:
            tl.store(p_kept + start + o_out, _round_randomly(new, seed), mask=is_kept)
        else:
            tl.store(p_kept + start + o_out, new, mask=is_kept)
    for start in range(V, V + K, OUT):
        old = tl.load(p_rows + start + o_out, mask=present, other=0.0).to(tl.float32)
        new = _matmul(to_right, old)
        tl.debug_barrier()
        if INT8:
            new = tl.where((tl.arange(0, KEPT) == 0)[:, None], new, _round_int8(new, seed, KEPT, OUT, OUT))
        if BF16:
            tl.store(p_kept + start + o_out, _round_randomly(new, seed), mask=is_kept)
        else:
            tl.store(p_kept + start + o_out, new, mask=is_kept)


@triton.jit
def _fold_dense_kernel(
    pool,
    totals,
    slots,
    states,
    first_rows,
    buffer_rows,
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
):
    i_state, i_rows = tl.program_id(0) // (V // ROWS), tl.program_id(0) % (V // ROWS)
    i_member, i_slot = i_state // n_slots, i_state % n_slots
    slot = tl.load(slots + i_slot).to(tl.int64)
    state = tl.load(states + i_member)
    o_n, o_k, o_v = tl.arange(0, N), tl.arange(0, K), i_rows * ROWS + tl.arange(0, ROWS)
    is_token = o_n < PERIOD
    stored_weight, new_weight = _weights(totals + (state + slot * HEADS) * PERIOD, o_n, is_token)
    p_rows = pool + (tl.load(buffer_rows + i_member) + slot * slot_rows + o_n)[:, None] * (V + K)
    left = tl.load(p_rows + o_v[None, :], mask=is_token[:, None], other=0.0).to(tl.float32) * new_weight[:, None]
    right = tl.load(p_rows + V + o_k[None, :], mask=is_token[:, None], other=0.0).to(tl.float32)
    p_stored = pool + (tl.load(first_rows + i_member) + slot * slot_rows) * (V + K) + o_v[:, None] * K + o_k[None, :]
    stored = tl.load(p_stored).to(tl.float32) * stored_weight + _matmul(tl.trans(left), right)
    if INT8:
        seed = tl.sum(new_weight, axis=0).to(tl.int32, bitcast=True)
        stored = _round_int8(stored, seed, ROWS, K, 32)
    if BF16:
        tl.store(p_stored, _round_randomly(stored, tl.sum(new_weight, axis=0).to(tl.int32, bitcast=True)))
    else:
        tl.store(p_stored, stored)


# 4 is the most that divides every rank. One warp (32 threads) per program lets the GPU hold the most programs.
CHUNK, APPEND_WARPS = 4, 1
FOLD_WARPS = {}  # by the number of rows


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

    `rule` is how a fold chooses what to keep: `rebasis` drops the weakest directions, `fastrebase` turns the
    stored ones towards the new tokens by one step of FastRebase.
    """

    def __init__(
        self, pool: torch.Tensor, key_heads: int, value_dim: int, key_dim: int, columns, period: int, rule="rebasis"
    ):
        super().__init__(pool, key_heads)
        assert rule in ("rebasis", "fastrebase"), rule
        self.rule = rule
        self.int8 = frozenset(filter(None, os.environ.get(INT8_ENV, "").split(",")))
        assert self.int8 <= {"stored", "dense", "buffer"} and not (self.int8 and rule == "fastrebase"), self.int8
        if self.int8:
            print(f"states rounded to int8: {sorted(self.int8)}, average {columns.float().mean():.1f} rows", flush=True)
        assert value_dim * key_dim == uneven.DENSE * (value_dim + key_dim) and value_dim == key_dim
        assert period in (4, 8, 16), period
        self.value_dim, self.key_dim, self.columns, self.period = value_dim, key_dim, columns.cpu(), period
        (layers, slots), heads, device = pool.shape[:2], columns.shape[1], pool.device
        self.heads, self.row = heads, value_dim + key_dim
        self.slot_rows = pool[0, 0].numel() // self.row
        stored_rows = self.slot_rows - heads * period  # per layer and slot, before the buffers
        places = uneven.places(self.columns, stored_rows)
        # The first row of every state and of its buffer in slot 0, `[layers, heads]`.
        self.first_rows = (places[..., 0] * slots * self.slot_rows + places[..., 1]).to(device)
        self.layer_buffers = [layer * slots * self.slot_rows + stored_rows for layer in range(layers)]
        self.buffer_rows = torch.tensor(self.layer_buffers, device=device)[:, None] + torch.arange(
            0, heads * period, period, device=device
        )
        self.states = torch.arange(layers, device=device)[:, None] * slots * heads + torch.arange(heads, device=device)
        self.totals = torch.full((layers, slots, heads, period), EMPTY, device=device)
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
        self.fold_groups = [
            (size, *(x[(self.columns == size).to(device)] for x in (self.states, self.first_rows, self.buffer_rows)))
            for size in self.columns.unique().tolist()
        ]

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
        if self.steps % self.period == 0:
            self.fold(slots)

    def decode(self, layer, mixed, a, b, A_log, dt_bias, slots, out):
        requests, heads, value_dim = out.shape
        assert mixed.is_contiguous() and a.is_contiguous() and b.is_contiguous()
        for dense, members, first_rows, ranks in self.append_groups[layer]:
            rows = DENSE_ROWS if dense else value_dim
            _append_kernel[(requests * len(members) * (value_dim // rows),)](
                *(mixed, a, b, A_log, dt_bias, out, self.pool, self.totals[layer], slots, self.position),
                *(members, first_rows, ranks, self.key_dim**-0.5, self.slot_rows, self.layer_buffers[layer]),
                MEMBERS=len(members),
                KEY_HEADS=self.key_heads,
                HEADS=heads,
                K=self.key_dim,
                V=value_dim,
                PERIOD=self.period,
                DENSE=dense,
                ROWS=rows,
                CHUNK=CHUNK,
                INT8="buffer" in self.int8,
                num_warps=APPEND_WARPS,
            )

    def fold(self, slots: torch.Tensor) -> None:
        """Fold the buffers of the requests in `slots` into their states, in all layers."""
        for size, *table in self.fold_groups:
            sizes = dict(HEADS=self.heads, K=self.key_dim, V=self.value_dim, PERIOD=self.period)
            sizes["BF16"] = self.pool.dtype == torch.bfloat16
            inputs = (self.pool, self.totals, slots, *table, len(slots), self.slot_rows)
            programs = len(table[0]) * len(slots)
            if size == uneven.DENSE:
                programs *= self.value_dim // DENSE_ROWS
                rows = max(self.period, 8)  # the least that Triton multiplies
                _fold_dense_kernel[(programs,)](
                    *inputs, **sizes, N=rows, ROWS=DENSE_ROWS, INT8="dense" in self.int8, num_warps=1
                )
            else:
                rebase = self.rule == "fastrebase"
                rows = 1 << (size + self.period - 1).bit_length()
                kept = 1 << (max(size, 8 if rebase else 4) - 1).bit_length()
                sizes |= dict(R=size, N=rows, KEPT=kept, STRIP=8, OUT=32 if rows <= 16 else 16, REBASE=rebase)
                sizes["INT8"] = "stored" in self.int8
                _fold_kernel[(programs,)](*inputs, **sizes, num_warps=FOLD_WARPS.get(rows, 1))
        self.reset(slots)

    def _rows(self, first_rows: torch.Tensor, count: int, slots: torch.Tensor) -> torch.Tensor:
        """Indices `[states, requests, count]` of rows in `pool` taken as `[rows, value_dim + key_dim]`."""
        rows = first_rows[:, None] + slots.long() * self.slot_rows
        return rows[..., None] + torch.arange(count, device=rows.device)

    def _members(self, layers: slice):
        """For every size of state in `layers`: the size, and which layers (from the start of `layers`) and heads have it."""
        for size in self.columns[layers].unique().tolist():
            yield size, *(x.to(self.pool.device) for x in (self.columns[layers] == size).nonzero(as_tuple=True))

    def expand(self, layers, slots):
        rows = self.pool.view(-1, self.row)
        shape = (*self.columns[layers].shape, len(slots), self.value_dim, self.key_dim)
        dense = torch.empty(shape, device=self.pool.device)  # [layers, heads, requests, ...]
        for size, layer, head in self._members(layers):
            stored = rows[self._rows(self.first_rows[layers][layer, head], size, slots)].float()
            if size == uneven.DENSE:
                dense[layer, head] = stored.reshape(*stored.shape[:2], self.value_dim, self.key_dim)
            else:
                dense[layer, head] = stored[..., : self.value_dim].mT @ stored[..., self.value_dim :]
        totals = self.totals[layers][:, slots.long()].transpose(1, 2)  # [layers, heads, requests, period]
        last = totals.amin(-1, keepdim=True).clamp_max(0)
        for i, buffer_rows in enumerate(self.buffer_rows[layers]):
            tokens = rows[self._rows(buffer_rows, self.period, slots)].float()
            weights = (last[i] - totals[i]).exp()[..., None]
            dense[i] *= last[i].exp()[..., None]
            dense[i] += (tokens[..., : self.value_dim] * weights).mT @ tokens[..., self.value_dim :]
        return dense.transpose(1, 2)

    def compress(self, layers, slots, dense):
        rows, dense = self.pool.view(-1, self.row), dense.transpose(1, 2)
        for size, layer, head in self._members(layers):
            states = dense[layer, head]
            if size != uneven.DENSE:
                if self.rule == "fastrebase":
                    left, right = _with_full_basis(states, size)
                else:
                    left, right = adaptive.factor(states, size, orthonormal=gram_schmidt)
                if "stored" in self.int8:
                    turn = torch.linalg.eigh(left.float().mT @ left.float())[1].flip(-1)  # strongest first
                    left, right = left.float() @ turn, right.float() @ turn
                states = torch.cat([left, right], dim=-2).mT.contiguous()
                if "stored" in self.int8:
                    states[..., 1:, :] = round_int8(states[..., 1:, :])
            elif "dense" in self.int8:
                states = round_int8(states.float())
            stored = adaptive.round_factors(states.float(), self.pool.dtype).to(self.pool.dtype)
            index = self._rows(self.first_rows[layers][layer, head], size, slots)
            rows[index] = stored.reshape(*index.shape, self.row)
        self.totals[layers, slots.long()] = EMPTY
