"""Fused Triton kernels for factored states: the per-token step and the Gram-Schmidt pass.

Both compute exactly what `lowrank_qwen.adaptive` defines in plain PyTorch. They exist for
speed only: every (request, head) pair is one program that loads its data once, works in
registers and stores once. As separate PyTorch operations the same work reads and writes the
factors dozens of times per token, which costs more than the dense kernel it replaces, and a
Gram-Schmidt pass takes a few hundred tiny operations.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from lowrank_qwen import adaptive, uneven


@triton.jit
def _round_randomly(x, seed):
    """`adaptive.round_factors`: float32 `x` in bfloat16, rounded up or down at random but right on average.

    The random bits are a hash of `x` and of `seed`, which must change from token to token: with
    a fixed one, a value that is stored again and again would be rounded the same way each time.
    """
    bits = x.to(tl.int32, bitcast=True)
    noise = (((bits ^ seed) * -1640531535) >> 16) & 0xFFFF  # the factor is 2^32 / golden ratio
    return ((bits + noise) >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _swap_pairs(x, N: tl.constexpr, R: tl.constexpr):
    """`adaptive._swap_pairs` for `[N, R]`. Partners are neighbours because those can sit in the same thread."""
    return tl.reshape(tl.flip(tl.reshape(x, [N, R // 2, 2]), 2), [N, R])


@triton.jit
def _swap_pairs_1d(x, R: tl.constexpr):
    return tl.reshape(tl.flip(tl.reshape(x, [R // 2, 2]), 1), [R])


@triton.jit
def _mirror_of_weakest(left, new_left, R: tl.constexpr, SPARE: tl.constexpr):
    """The unit normal of the reflection in `adaptive._reflect_weakest_out`: `[R]` and its entry for the new column.

    The Gram matrix of all R + 1 columns is that of `left` with one more row and column, held
    apart (`border` and `corner`) since tensor sizes must be powers of two here.
    """
    o_r = tl.arange(0, R)
    diagonal = o_r[:, None] == o_r[None, :]
    # In full float32: by default `tl.dot` rounds its inputs to about three digits (TF32), which
    # hides every direction with less than about a thousandth of the state's energy.
    gram = tl.dot(tl.trans(left), left, input_precision="ieee")
    border = tl.sum(left * new_left[:, None], axis=0)
    corner = tl.sum(new_left * new_left)
    # Relative to the whole state's energy, or the inverse of a tiny state would overflow.
    scale = 1.0 / tl.maximum(tl.sum(tl.sum(tl.where(diagonal, gram, 0.0), axis=1), axis=0) + corner, 1e-30)
    gram, border, corner = gram * scale, border * scale, corner * scale
    ridge = 1.1920929e-06  # `adaptive.negligible`

    # Gauss-Jordan elimination, in the form that keeps the matrix symmetric ("sweeping"): one row
    # is all a step needs to read. `inverse` ends at minus the inverse of the [R, R] part, `border`
    # at that inverse times the border, and `corner` at what the other columns leave of the last.
    # The last two take part in every step. Computed from the finished inverse instead, `corner`
    # had rounding errors of many times the ridge, which made the kernel return NaN on real states.
    inverse = gram + tl.where(diagonal, ridge, 0.0)
    if SPARE:
        # The last column is empty and has to stay so. With the energy of a whole state, and no
        # overlap with any other, it is never the weakest and gets no share in the mirror.
        inverse += tl.where(diagonal & (o_r[None, :] == R - 1), 1.0, 0.0)
    corner += ridge
    for j in tl.static_range(R):
        is_j = o_r == j
        row = tl.sum(tl.where(is_j[:, None], inverse, 0.0), axis=0)
        pivot = tl.sum(tl.where(is_j, row, 0.0), axis=0)
        last = tl.sum(tl.where(is_j, border, 0.0), axis=0)
        row = tl.where(is_j, -1.0, row)
        inverse = tl.where(is_j[:, None] | is_j[None, :], 0.0, inverse) - row[:, None] * (row / pivot)[None, :]
        border = tl.where(is_j, 0.0, border) - row * (last / pivot)
        corner -= last * (last / pivot)
    inverse, solved_border, remainder = -inverse, border, tl.maximum(corner, ridge)

    # Start from the first column with the largest entry on the diagonal of the whole inverse.
    entries = tl.sum(tl.where(diagonal, inverse, 0.0), axis=1) + solved_border * solved_border / remainder
    largest, first = tl.max(entries, axis=0, return_indices=True)
    first = tl.where(1.0 / remainder > largest, R, first)
    weakest = (o_r == first).to(tl.float32)
    weakest_last = (first == R).to(tl.float32)
    for _ in tl.static_range(3):
        weakest_last = (weakest_last - tl.sum(solved_border * weakest, axis=0)) / remainder
        weakest = tl.sum(inverse * weakest[None, :], axis=1) - solved_border * weakest_last
        length = tl.sqrt(tl.sum(weakest * weakest, axis=0) + weakest_last * weakest_last)
        weakest, weakest_last = weakest / length, weakest_last / length
    weakest_last += tl.where(weakest_last >= 0, 1.0, -1.0)
    length = tl.sqrt(tl.sum(weakest * weakest, axis=0) + weakest_last * weakest_last)
    return weakest / length, weakest_last / length


@triton.jit
def _load_token(
    mixed,
    a,
    b,
    A_log,
    dt_bias,
    scale,
    i_request,
    i_head,
    rows,
    KEY_HEADS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    """What one head gets from one token: query, key (both normalised), `rows` of the value, decay and write strength."""
    # A row of `mixed` is [queries of all key heads | keys of all key heads | values of all heads].
    i_key_head = i_head // (HEADS // KEY_HEADS)
    row = mixed + i_request * (2 * KEY_HEADS * K + HEADS * V)
    query = tl.load(row + i_key_head * K + tl.arange(0, K)).to(tl.float32)
    key = tl.load(row + (KEY_HEADS + i_key_head) * K + tl.arange(0, K)).to(tl.float32)
    value = tl.load(row + 2 * KEY_HEADS * K + i_head * V + rows).to(tl.float32)
    query = query / tl.sqrt(tl.sum(query * query) + 1e-6) * scale
    key = key / tl.sqrt(tl.sum(key * key) + 1e-6)

    # Gates: decay = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b).
    x = tl.load(a + i_request * HEADS + i_head).to(tl.float32) + tl.load(dt_bias + i_head).to(tl.float32)
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    decay = tl.exp(-tl.exp(tl.load(A_log + i_head).to(tl.float32)) * softplus)
    beta = 1.0 / (1.0 + tl.exp(-tl.load(b + i_request * HEADS + i_head).to(tl.float32)))
    return query, key, value, decay, beta


@triton.jit
def _step_kernel(
    mixed,
    a,
    b,
    A_log,
    dt_bias,
    out,
    states,
    slots,
    turn,
    members,
    places,
    scale,
    slot_size,
    MEMBERS: tl.constexpr,
    KEY_HEADS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    R: tl.constexpr,
    ROTATE: tl.constexpr,
    REBASIS: tl.constexpr,
    REPAIR: tl.constexpr,
    SPARE: tl.constexpr,
    BF16: tl.constexpr,
):
    i_request, i_head = tl.program_id(0) // MEMBERS, tl.program_id(0) % MEMBERS
    place = i_head * (V + K) * R
    if places is not None:
        place = tl.load(places + i_head) * ((V + K) * R)
        i_head = tl.load(members + i_head)
    o_k, o_v, o_r = tl.arange(0, K), tl.arange(0, V), tl.arange(0, R)

    # SGLang pads a decode batch up to a fixed size with requests whose slot is -1.
    slot = tl.load(slots + i_request).to(tl.int64)
    if slot >= 0:
        query, key, value, decay, beta = _load_token(
            mixed, a, b, A_log, dt_bias, scale, i_request, i_head, o_v, KEY_HEADS, HEADS, K, V
        )

        # A state is `left` [V, R] followed by `right` [K, R].
        p_state = states + slot * slot_size + place
        p_left = p_state + o_v[:, None] * R + o_r[None, :]
        p_right = p_state + V * R + o_k[:, None] * R + o_r[None, :]
        left = tl.load(p_left).to(tl.float32) * decay
        right = tl.load(p_right).to(tl.float32)

        # `adaptive.step`: read, and write the part of the key that lies inside the basis.
        coordinates = tl.sum(right * key[:, None], axis=0)
        write = beta * (value - tl.sum(left * coordinates[None, :], axis=1))
        read = tl.sum(right * query[:, None], axis=0)
        output = tl.sum(left * read[None, :], axis=1) + write * tl.sum(key * query)
        tl.store(out + (i_request * HEADS + i_head) * V + o_v, output.to(out.dtype.element_ty))

        outside = key - tl.sum(right * coordinates[None, :], axis=1)
        correction = tl.sum(right * outside[:, None], axis=0)
        outside -= tl.sum(right * correction[None, :], axis=1)
        left += write[:, None] * (coordinates + correction)[None, :]
        length = tl.sqrt(tl.sum(outside * outside))
        fresh = tl.where(length > 2.0 * tl.sqrt(tl.sum(correction * correction)), 1.0, 0.0)
        new_left = write * (length * fresh)
        new_right = outside * (fresh / tl.maximum(length, 1e-30))

        if ROTATE:
            # `adaptive._repair_pairs` and `adaptive._rotate_pairs`. Both mix the two columns of a
            # pair, so they are combined into one mix, which rewrites the columns only once.
            partner_left, partner_right = _swap_pairs(left, V, R), _swap_pairs(right, K, R)
            size = tl.sum(right * right, axis=0)
            size = tl.where(size > 0, size, 1.0)
            half_overlap = 0.5 * tl.sum(right * partner_right, axis=0)
            keep_left, keep_right = 0.5 + 0.5 * size, 1.5 - 0.5 * size

            # Energies and overlaps that the `left` columns have once they are repaired.
            stored_energy = tl.sum(left * left, axis=0)
            stored_overlap = tl.sum(left * partner_left, axis=0)
            energy = (
                keep_left * keep_left * stored_energy
                + 2.0 * keep_left * half_overlap * stored_overlap
                + half_overlap * half_overlap * _swap_pairs_1d(stored_energy, R)
            )
            overlap = (keep_left * _swap_pairs_1d(keep_left, R) + half_overlap * half_overlap) * stored_overlap + (
                keep_left * stored_energy + _swap_pairs_1d(keep_left * stored_energy, R)
            ) * half_overlap

            first = o_r % 2 == 0
            gap = _swap_pairs_1d(energy, R) - energy
            slope = tl.where(first, gap, -gap) / (2.0 * overlap)  # as seen from the pair's first column
            tangent = tl.where(slope >= 0, 1.0, -1.0) / (tl.abs(slope) + tl.sqrt(1.0 + slope * slope))
            tangent = tl.where(overlap != 0, tangent, 0.0)
            cosine = 1.0 / tl.sqrt(1.0 + tangent * tangent)
            sine = tl.where(first, -1.0, 1.0) * cosine * tangent
            left = (cosine * keep_left + sine * half_overlap)[None, :] * left + (
                cosine * half_overlap + sine * _swap_pairs_1d(keep_left, R)
            )[None, :] * partner_left
            right = (cosine * keep_right - sine * half_overlap)[None, :] * right + (
                sine * _swap_pairs_1d(keep_right, R) - cosine * half_overlap
            )[None, :] * partner_right

        if REPAIR:
            # `adaptive._repair_column`. Moving the columns past a fixed place instead of counting
            # the tokens is five times slower at rank 16, probably for want of registers.
            chosen = o_r == tl.load(turn) % R
            left_column = tl.sum(tl.where(chosen[None, :], left, 0.0), axis=1)
            right_column = tl.sum(tl.where(chosen[None, :], right, 0.0), axis=1)
            overlap = tl.sum(right * right_column[:, None], axis=0)
            size = tl.sum(right_column * right_column)
            overlap = tl.where(chosen, 0.0, overlap)
            left += left_column[:, None] * tl.where(chosen, 0.5 * size - 0.5, overlap)[None, :]
            right_column = right_column * (1.5 - 0.5 * size) - tl.sum(right * overlap[None, :], axis=1)
            right = tl.where(chosen[None, :], right_column[:, None], right)

        if REBASIS:
            # `adaptive._reflect_weakest_out`. The extra column exists only here, not in the pool.
            normal, normal_last = _mirror_of_weakest(left, new_left, R, SPARE)
            left -= 2.0 * (tl.sum(left * normal[None, :], axis=1) + new_left * normal_last)[:, None] * normal[None, :]
            right -= (
                2.0 * (tl.sum(right * normal[None, :], axis=1) + new_right * normal_last)[:, None] * normal[None, :]
            )
        else:
            # `adaptive._replace_weakest_column`.
            if ROTATE:
                # A rotation moves this much energy from one column of a pair to the other.
                energy += tl.where(first, -1.0, 1.0) * tangent * overlap
            else:
                energy = tl.sum(left * left, axis=0)
            weakest = tl.argmin(energy, axis=0)
            swap = (o_r == weakest) & (tl.sum(new_left * new_left) > tl.min(energy, axis=0))
            left = tl.where(swap[None, :], new_left[:, None], left)
            right = tl.where(swap[None, :], new_right[:, None], right)

        if ROTATE:
            # `adaptive._next_round`. The columns are shuffled in registers and stored in place;
            # storing them at shifted addresses instead makes the kernel several times slower.
            seat = tl.where(o_r % 2 == 0, o_r // 2, R - 1 - o_r // 2)
            seat = tl.where(seat == 0, 0, tl.where(seat == 1, R - 1, seat - 1))
            source = tl.where(seat < R // 2, 2 * seat, 2 * (R - 1 - seat) + 1)
            left = tl.gather(left, tl.broadcast_to(source[None, :], V, R), 1)
            right = tl.gather(right, tl.broadcast_to(source[None, :], K, R), 1)
        if BF16:
            seed = tl.sum(coordinates).to(tl.int32, bitcast=True)  # depends on the token, the head and the state
            tl.store(p_left, _round_randomly(left, seed))
            tl.store(p_right, _round_randomly(right, seed))
        else:
            tl.store(p_left, left)
            tl.store(p_right, right)
    else:
        tl.store(out + (i_request * HEADS + i_head) * V + o_v, tl.zeros([V], dtype=out.dtype.element_ty))


# Threads per program, divided by 32. With the fewest the GPU holds the most programs at once, which
# hides the time they spend waiting for memory: 15% faster than Triton's default of 4.
STEP_WARPS = 1


@triton.jit
def _dense_step_kernel(
    mixed,
    a,
    b,
    A_log,
    dt_bias,
    out,
    states,
    slots,
    members,
    places,
    scale,
    slot_size,
    MEMBERS: tl.constexpr,
    KEY_HEADS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    ROWS: tl.constexpr,
    BF16: tl.constexpr,
):
    """`adaptive.dense_step`, for `ROWS` rows of a state per program: they do not depend on each other."""
    i_state, i_rows = tl.program_id(0) // (V // ROWS), tl.program_id(0) % (V // ROWS)
    i_request, i_member = i_state // MEMBERS, i_state % MEMBERS
    i_head = tl.load(members + i_member)
    o_k, o_v = tl.arange(0, K), i_rows * ROWS + tl.arange(0, ROWS)
    p_out = out + (i_request * HEADS + i_head) * V + o_v
    slot = tl.load(slots + i_request).to(tl.int64)
    if slot >= 0:
        query, key, value, decay, beta = _load_token(
            mixed, a, b, A_log, dt_bias, scale, i_request, i_head, o_v, KEY_HEADS, HEADS, K, V
        )
        p_state = states + slot * slot_size + tl.load(places + i_member) * (V * K) + o_v[:, None] * K + o_k[None, :]
        state = tl.load(p_state).to(tl.float32) * decay
        write = beta * (value - tl.sum(state * key[None, :], axis=1))
        state += write[:, None] * key[None, :]
        output = tl.sum(state * query[None, :], axis=1)
        tl.store(p_out, output.to(out.dtype.element_ty))
        if BF16:
            tl.store(p_state, _round_randomly(state, tl.sum(output).to(tl.int32, bitcast=True)))
        else:
            tl.store(p_state, state)
    else:
        tl.store(p_out, tl.zeros([ROWS], dtype=out.dtype.element_ty))


# Rows of a dense state per program. 16 and 32 (as in SGLang's kernel) are about equally fast; all 128 at once
# make a step of the 4B with uneven ranks 2 ms slower (float32, average 16, batch 256), probably for want of registers.
DENSE_ROWS = 16


class GroupPlaces(NamedTuple):
    """Where the states of a `uneven.Group` lie, for heads that do not simply follow one another."""

    columns: int
    heads: torch.Tensor
    """int32 `[members]`: their numbers within the layer."""
    places: torch.Tensor
    """int64 `[members]`: where each state begins in slot 0, counted from the start of the pool in states of this size.

    Not in numbers: the compiler would not see that the addresses are aligned, and load one number at a time.
    """
    slot_size: int
    """Numbers from one slot to the next."""


def step_group(mixed, a, b, A_log, dt_bias, pool, slots, out, key_heads: int, group: GroupPlaces, turn=None) -> None:
    """`step` with the rule `rebasis`, or a dense step, for some heads of a layer, whose states lie anywhere in `pool`."""
    requests, heads, value_dim = out.shape
    key_dim = value_dim  # what makes a dense state as large as 64 columns
    assert mixed.shape == (requests, 2 * key_heads * key_dim + heads * value_dim)
    assert mixed.is_contiguous() and a.is_contiguous() and b.is_contiguous() and pool.is_contiguous()
    assert pool.dtype in (torch.float32, torch.bfloat16)
    members = len(group.heads)
    sizes = dict(MEMBERS=members, KEY_HEADS=key_heads, HEADS=heads, K=key_dim, V=value_dim)
    inputs, table = (mixed, a, b, A_log, dt_bias, out, pool, slots), (group.heads, group.places)
    scale, bf16 = key_dim**-0.5, pool.dtype == torch.bfloat16
    if group.columns == uneven.DENSE:
        _dense_step_kernel[(requests * members * (value_dim // DENSE_ROWS),)](
            *(*inputs, *table, scale, group.slot_size), **sizes, ROWS=DENSE_ROWS, BF16=bf16, num_warps=STEP_WARPS
        )
        return
    _step_kernel[(requests * members,)](
        *(*inputs, turn, *table, scale, group.slot_size),
        **sizes,
        R=group.columns,
        ROTATE=False,
        REBASIS=True,
        REPAIR=turn is not None,
        SPARE=False,
        BF16=bf16,
        num_warps=_step_warps("rebasis", group.columns, pool.dtype),
    )


def _step_warps(rule: str, rank: int, dtype: torch.dtype) -> int:
    # Float32 `rebasis` at rank 16 seems to run out of registers with 32 threads: 6.0 ms per step of the
    # 4B at batch 256, against 4.2 ms with 64. Bfloat16 is faster with 32 (2.9 ms against 4.3).
    crowded = rule == "rebasis" and rank >= 16 and dtype == torch.float32
    return 2 * STEP_WARPS if crowded else STEP_WARPS


def step(mixed, a, b, A_log, dt_bias, states, slots, out, key_heads: int, rule: str, turn=None, spare=False) -> None:
    """Advance the factored states of a batch of requests by one token, in place.

    Fuses the gating, the key/query normalisation (as SGLang's dense decode kernel does) and
    `adaptive.step` with any rule but `svd`. Inputs and `out` are those of
    `sglang_states.StateStore.decode`; `states` is one layer's pool
    `[slots, heads, value_dim + key_dim, rank]`, in float32 or bfloat16. The arithmetic is
    float32 either way. `turn` is that of `adaptive.step`, as an int32 tensor with one element, so
    that a recorded CUDA graph sees it change. With `spare` the last column stays empty, which
    makes the rank one less than the number of columns (see `AdaptiveState.columns`).
    """
    assert rule in ("greedy", "rotate", "rebasis"), f"no fused kernel for rule {rule!r}"
    assert not spare or (rule == "rebasis" and turn is None), "only float32 `rebasis` can leave a column empty"
    requests, heads, value_dim = out.shape
    rank, key_dim = states.shape[-1], states.shape[-2] - value_dim
    sizes = (key_dim, value_dim, rank)
    assert all(size & (size - 1) == 0 for size in sizes), f"sizes must be powers of two, got {sizes}"
    assert states.dtype in (torch.float32, torch.bfloat16) and states.shape[1] == heads
    # The kernel indexes its inputs as dense arrays.
    assert mixed.shape == (requests, 2 * key_heads * key_dim + heads * value_dim)
    assert mixed.is_contiguous() and a.is_contiguous() and b.is_contiguous() and states.is_contiguous()

    _step_kernel[(requests * heads,)](
        mixed,
        a,
        b,
        A_log,
        dt_bias,
        out,
        states,
        slots,
        turn,
        None,
        None,
        key_dim**-0.5,
        heads * (value_dim + key_dim) * rank,
        MEMBERS=heads,
        KEY_HEADS=key_heads,
        HEADS=heads,
        K=key_dim,
        V=value_dim,
        R=rank,
        ROTATE=rule == "rotate",
        REBASIS=rule == "rebasis",
        REPAIR=turn is not None,
        SPARE=spare,
        BF16=states.dtype == torch.bfloat16,
        num_warps=_step_warps(rule, rank, states.dtype),
    )


@triton.jit
def _gram_schmidt_kernel(columns, basis, negligible_length, N: tl.constexpr, M: tl.constexpr):
    pointers = tl.program_id(0) * N * M + tl.arange(0, N)[:, None] * M + tl.arange(0, M)[None, :]
    b_columns = tl.load(columns + pointers)
    b_basis = tl.zeros([N, M], dtype=tl.float32)
    for j in tl.static_range(M):
        is_j = tl.arange(0, M)[None, :] == j
        column = tl.sum(tl.where(is_j, b_columns, 0.0), axis=1)
        original_length = tl.sqrt(tl.sum(column * column))
        # Twice: the second pass removes what rounding left behind.
        column -= tl.sum(b_basis * tl.sum(b_basis * column[:, None], axis=0)[None, :], axis=1)
        column -= tl.sum(b_basis * tl.sum(b_basis * column[:, None], axis=0)[None, :], axis=1)
        length = tl.sqrt(tl.sum(column * column))
        scale = tl.where(length > negligible_length * original_length, 1.0 / tl.maximum(length, 1e-30), 0.0)
        b_basis = tl.where(is_j, (column * scale)[:, None], b_basis)
    tl.store(basis + pointers, b_basis)


def gram_schmidt(columns: torch.Tensor) -> torch.Tensor:
    """`adaptive._orthonormal` for float32 `[..., n, m]` with a power of two for `n`, in one kernel."""
    n, m = columns.shape[-2:]
    if m & (m - 1):  # fill up with empty columns, which stay empty
        return gram_schmidt(F.pad(columns, (0, (1 << m.bit_length()) - m)))[..., :m]
    assert columns.dtype == torch.float32 and n & (n - 1) == 0 and m & (m - 1) == 0, (columns.dtype, n, m)
    columns = columns.contiguous()
    basis = torch.empty_like(columns)
    _gram_schmidt_kernel[(columns.numel() // (n * m),)](
        columns, basis, adaptive.negligible(columns.dtype) ** 0.5, N=n, M=m
    )
    return basis
