"""Fused Triton kernels for the two published low-rank methods, SinkState and FastRebase.

Neither paper released code; these follow the papers' equations. Both methods store a state as
rows, `S = decay * sum_c left_c right_c^T + sum_j weight_j left_j right_j^T`: the *core* holds the
compressed past, the *buffer* the last few tokens. A row is `left` `[value_dim]` followed by
`right` `[key_dim]`. A token only appends one row (`append_step`, the same for both), and every
few tokens the buffer is folded into the core: `rebase` for FastRebase, `local_svd` for
SinkState. Heads that need too many directions keep a dense state in place of the core rows
(rank -1), and `fold_dense` folds their buffer.

All tensors have `[layers, slots, heads]` as leading dimensions, called a *state* below.
"""

import torch
import triton
import triton.language as tl

from lowrank_qwen.sglang_adaptive.kernels import _round_randomly


@triton.jit
def _matmul(x, y):
    """Matrix product in full float32; `tl.dot` alone rounds its inputs to about three digits (TF32)."""
    return tl.dot(x, y, input_precision="ieee")


@triton.jit
def _append_step_kernel(
    mixed,
    a,
    b,
    A_log,
    dt_bias,
    out,
    core,
    buffer,
    weights,
    core_decay,
    ranks,
    position,
    slots,
    scale,
    KEY_HEADS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BUFFER: tl.constexpr,
    CHUNK: tl.constexpr,
):
    i_request, i_head = tl.program_id(0) // HEADS, tl.program_id(0) % HEADS
    i_key_head = i_head // (HEADS // KEY_HEADS)
    o_k, o_v, o_c = tl.arange(0, K), tl.arange(0, V), tl.arange(0, CHUNK)
    slot = tl.load(slots + i_request).to(tl.int64)
    if slot >= 0:
        row = mixed + i_request * (2 * KEY_HEADS * K + HEADS * V)
        query = tl.load(row + i_key_head * K + o_k).to(tl.float32)
        key = tl.load(row + (KEY_HEADS + i_key_head) * K + o_k).to(tl.float32)
        value = tl.load(row + 2 * KEY_HEADS * K + i_head * V + o_v).to(tl.float32)
        query = query / tl.sqrt(tl.sum(query * query) + 1e-6) * scale
        key = key / tl.sqrt(tl.sum(key * key) + 1e-6)

        x = tl.load(a + i_request * HEADS + i_head).to(tl.float32) + tl.load(dt_bias + i_head).to(tl.float32)
        softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        decay = tl.exp(-tl.exp(tl.load(A_log + i_head).to(tl.float32)) * softplus)
        beta = 1.0 / (1.0 + tl.exp(-tl.load(b + i_request * HEADS + i_head).to(tl.float32)))

        # S q and S k in one pass over the rows. A dense core is read as `value_dim` rows as well:
        # its i-th row is `right`, and `left` is the i-th unit vector. Holding all of it at once
        # would reserve registers in every program and leave room for few of them on the GPU.
        state = slot * HEADS + i_head
        rank = tl.load(ranks + state)
        filled = tl.load(position)  # buffer rows written before this token
        is_dense = rank < 0
        dense = is_dense.to(tl.int32)
        rows, stride, skip = rank * (1 - dense) + V * dense, V * (1 - dense) + K, V * (1 - dense)
        at_query, at_key = tl.zeros([V], dtype=tl.float32), tl.zeros([V], dtype=tl.float32)
        p_core = core + state * V * K
        for start in range(0, rows, CHUNK):
            index = (start + o_c)[:, None]
            right = tl.load(p_core + index * stride + skip + o_k[None, :], mask=index < rows, other=0.0).to(tl.float32)
            left = tl.load(p_core + index * stride + o_v[None, :], mask=(index < rows) & ~is_dense, other=0.0).to(
                tl.float32
            )
            left = tl.where(is_dense, (index == o_v[None, :]).to(tl.float32), left)
            along_query, along_key = tl.sum(right * query[None, :], axis=1), tl.sum(right * key[None, :], axis=1)
            at_query += tl.sum(left * along_query[:, None], axis=0)
            at_key += tl.sum(left * along_key[:, None], axis=0)
        p_core_decay = core_decay + state
        total_decay = tl.load(p_core_decay)
        at_query *= total_decay
        at_key *= total_decay

        p_buffer = buffer + state * BUFFER * (V + K)
        p_weights = weights + state * BUFFER
        for start in range(0, filled, CHUNK):
            index = start + o_c
            used = index < filled
            p_rows = p_buffer + index[:, None] * (V + K)
            weight = tl.load(p_weights + index, mask=used, other=0.0)
            left = tl.load(p_rows + o_v[None, :], mask=used[:, None], other=0.0).to(tl.float32)
            right = tl.load(p_rows + V + o_k[None, :], mask=used[:, None], other=0.0).to(tl.float32)
            along_query, along_key = tl.sum(right * query[None, :], axis=1), tl.sum(right * key[None, :], axis=1)
            at_query += tl.sum(left * (weight * along_query)[:, None], axis=0)
            at_key += tl.sum(left * (weight * along_key)[:, None], axis=0)
            tl.store(p_weights + index, weight * decay, mask=used)

        # The delta rule S <- decay S + write key^T, with write = beta (value - decay S key).
        write = beta * (value - decay * at_key)
        output = decay * at_query + write * tl.sum(key * query)
        tl.store(out + (i_request * HEADS + i_head) * V + o_v, output.to(out.dtype.element_ty))
        tl.store(p_buffer + filled * (V + K) + o_v, write)
        tl.store(p_buffer + filled * (V + K) + V + o_k, key)
        tl.store(p_weights + filled, 1.0)
        tl.store(p_core_decay, total_decay * decay)
    else:
        tl.store(out + (i_request * HEADS + i_head) * V + o_v, tl.zeros([V], dtype=out.dtype.element_ty))


# Small chunks and few threads per program: the GPU then holds many programs at once, which hides
# the time each spends waiting for memory (`scripts/format_speed.py`).
STEP_CHUNK, STEP_WARPS = 8, 1


def append_step(mixed, a, b, A_log, dt_bias, out, core, buffer, weights, core_decay, ranks, position, slots, key_heads):
    """One token per request through one layer. `core` ... `ranks` are that layer's `[slots, heads, ...]` tensors."""
    requests, heads, value_dim = out.shape
    key_dim = core.shape[-1]
    assert mixed.is_contiguous() and a.is_contiguous() and b.is_contiguous()
    _append_step_kernel[(requests * heads,)](
        mixed,
        a,
        b,
        A_log,
        dt_bias,
        out,
        core,
        buffer,
        weights,
        core_decay,
        ranks,
        position,
        slots,
        key_dim**-0.5,
        KEY_HEADS=key_heads,
        HEADS=heads,
        K=key_dim,
        V=value_dim,
        BUFFER=buffer.shape[-2],
        CHUNK=STEP_CHUNK,
        num_warps=STEP_WARPS,
    )


@triton.jit
def _state(pairs, slots, n_slots, SLOTS, HEADS):
    """The state index of this program: `pairs` lists (layer * heads + head), and every pair runs for every slot."""
    pid = tl.program_id(0)
    pair = tl.load(pairs + pid // n_slots).to(tl.int64)
    slot = tl.load(slots + pid % n_slots).to(tl.int64)
    return (pair // HEADS * SLOTS + slot) * HEADS + pair % HEADS


@triton.jit
def _fold_dense_kernel(
    core,
    buffer,
    weights,
    core_decay,
    ranks,
    pairs,
    slots,
    n_slots,
    SLOTS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BUFFER: tl.constexpr,
    B: tl.constexpr,
    BF16: tl.constexpr,
):
    state = _state(pairs, slots, n_slots, SLOTS, HEADS)
    if tl.load(ranks + state) < 0:
        o_k, o_v, o_b = tl.arange(0, K), tl.arange(0, 16), tl.arange(0, B)
        used = o_b < BUFFER
        p_rows = buffer + state * BUFFER * (V + K) + o_b[:, None] * (V + K)
        weight = tl.load(weights + state * BUFFER + o_b, mask=used, other=0.0)
        right = tl.load(p_rows + V + o_k[None, :], mask=used[:, None], other=0.0).to(tl.float32) * weight[:, None]
        decay = tl.load(core_decay + state)
        seed = (tl.sum(weight, axis=0) + decay).to(tl.int32, bitcast=True)
        for start in range(0, V, 16):
            left = tl.load(p_rows + start + o_v[None, :], mask=used[:, None], other=0.0).to(tl.float32)
            p_core = core + state * V * K + (start + o_v)[:, None] * K + o_k[None, :]
            folded = tl.load(p_core).to(tl.float32) * decay + _matmul(tl.trans(left), right)
            if BF16:
                tl.store(p_core, _round_randomly(folded, seed))
            else:
                tl.store(p_core, folded)
        tl.store(weights + state * BUFFER + o_b, tl.zeros([B], dtype=tl.float32), mask=used)
        tl.store(core_decay + state, 1.0)


@triton.jit
def _add_row(basis, triangle, row, j, negligible_length, N: tl.constexpr):
    """One step of `rows = triangle @ basis` (QR by Gram-Schmidt) for the `j`-th of `N` rows.

    Rows of `basis` are orthonormal, or zero where a row adds nothing to those before it.
    """
    is_j = tl.arange(0, N) == j
    original = tl.sqrt(tl.sum(row * row))
    along = tl.sum(basis * row[None, :], axis=1)
    row -= tl.sum(basis * along[:, None], axis=0)
    more = tl.sum(basis * row[None, :], axis=1)  # against rounding
    row -= tl.sum(basis * more[:, None], axis=0)
    length = tl.sqrt(tl.sum(row * row))
    length = tl.where(length > negligible_length * original, length, 0.0)
    inverse = tl.where(length > 0, 1.0 / tl.maximum(length, 1e-30), 0.0)
    basis = tl.where(is_j[:, None], (row * inverse)[None, :], basis)
    triangle = tl.where(is_j[:, None], tl.where(is_j, length, along + more)[None, :], triangle)
    return basis, triangle


# FastRebase, Algorithm 1, in three kernels. They walk through the rows of W (value side,
# orthonormal) and U (key side) in chunks, as many as the rank of the head needs.


@triton.jit
def _rebase_project_kernel(
    core,
    buffer,
    weights,
    core_decay,
    ranks,
    pairs,
    slots,
    n_slots,
    negligible_length,
    SLOTS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BUFFER: tl.constexpr,
    P: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Lines 6 to 14: split the `P` oldest tokens into a part along W and new directions Q.

    U becomes M_parallel, and the tokens' buffer rows (v | k) become (Q | M_orthogonal).
    """
    state = _state(pairs, slots, n_slots, SLOTS, HEADS)
    o_k, o_v, o_c, o_p = tl.arange(0, K), tl.arange(0, V), tl.arange(0, CHUNK), tl.arange(0, P)
    rank = tl.load(ranks + state)
    decay = tl.load(core_decay + state)
    p_core = core + state * V * K
    p_tokens = buffer + state * BUFFER * (V + K) + o_p[:, None] * (V + K)
    rest = tl.load(p_tokens + o_v[None, :])
    keys = tl.load(p_tokens + V + o_k[None, :]) * tl.load(weights + state * BUFFER + o_p)[:, None]
    original = tl.sqrt(tl.sum(rest * rest, axis=1))
    for again in range(2):  # the second time only removes what rounding left behind
        along_W = tl.zeros([P, V], dtype=tl.float32)
        for start in range(0, rank, CHUNK):
            index = (start + o_c)[:, None]
            p_rows = p_core + index * (V + K)
            W = tl.load(p_rows + o_v[None, :], mask=index < rank, other=0.0)
            along = _matmul(rest, tl.trans(W))
            along_W += _matmul(along, W)
            if again == 0:
                U = tl.load(p_rows + V + o_k[None, :], mask=index < rank, other=0.0)
                tl.store(p_rows + V + o_k[None, :], U * decay + _matmul(tl.trans(along), keys), mask=index < rank)
        rest -= along_W
    Q, triangle = tl.zeros([P, V], dtype=tl.float32), tl.zeros([P, P], dtype=tl.float32)
    for j in range(P):
        is_j = o_p == j
        row = tl.sum(tl.where(is_j[:, None], rest, 0.0), axis=0)
        # What is left of a token that adds nothing new is rounding error: judge by its full length.
        size = tl.sum(tl.where(is_j, original, 0.0))
        row = tl.where(tl.sum(row * row) > (negligible_length * size) * (negligible_length * size), row, 0.0)
        Q, triangle = _add_row(Q, triangle, row, j, negligible_length, P)
    tl.store(p_tokens + o_v[None, :], Q)
    tl.store(p_tokens + V + o_k[None, :], _matmul(tl.trans(triangle), keys))


@triton.jit
def _inverse_cholesky(matrix, N: tl.constexpr):
    """L and L^-1 of the Cholesky factorisation `matrix = L L^T`."""
    o_n = tl.arange(0, N)
    L, inverse = tl.zeros([N, N], dtype=tl.float32), tl.where(o_n[:, None] == o_n[None, :], 1.0, 0.0)
    for j in range(N):
        is_j = o_n == j
        column = tl.sum(tl.where(is_j[None, :], matrix, 0.0), axis=1)
        pivot = 1.0 / tl.sqrt(tl.sum(tl.where(is_j, column, 0.0)))
        column = tl.where(o_n >= j, column * pivot, 0.0)
        matrix -= column[:, None] * column[None, :]
        L = tl.where(is_j[None, :], column[:, None], L)
        row = tl.sum(tl.where(is_j[:, None], inverse, 0.0), axis=0) * pivot
        inverse = tl.where(is_j[:, None], row[None, :], inverse - column[:, None] * row[None, :])
    return L, inverse


@triton.jit
def _rebase_solve_kernel(
    core,
    buffer,
    weights,
    core_decay,
    ranks,
    pairs,
    slots,
    n_slots,
    solutions,
    factors,
    loading,
    SLOTS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BUFFER: tl.constexpr,
    P: tl.constexpr,
    R: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Lines 15 and 16: solve S (M_parallel M_parallel^T + loading) = M_orthogonal M_parallel^T.

    By a Cholesky factorisation G G^T in blocks of `CHUNK` rows, of which only a few are in
    registers at a time; `factors` holds the others (and the inverses of the diagonal blocks).
    """
    state = _state(pairs, slots, n_slots, SLOTS, HEADS)
    program = tl.program_id(0).to(tl.int64)
    o_k, o_c, o_p = tl.arange(0, K), tl.arange(0, CHUNK), tl.arange(0, P)
    rank = tl.load(ranks + state)
    blocks = (rank + CHUNK - 1) // CHUNK
    p_keys = core + state * V * K + V + o_c[:, None] * (V + K) + o_k[None, :]  # of M_parallel's first block
    p_solution = solutions + program * P * R + o_p[:, None] * R + o_c[None, :]
    p_factor = factors + program * R * R + o_c[:, None] * R + o_c[None, :]
    M_orthogonal = tl.load(buffer + state * BUFFER * (V + K) + o_p[:, None] * (V + K) + V + o_k[None, :])

    trace = 0.0
    for i in range(blocks):
        M_i = tl.load(p_keys + i * CHUNK * (V + K), mask=(i * CHUNK + o_c < rank)[:, None], other=0.0)
        trace += tl.sum(tl.sum(M_i * M_i, axis=1), axis=0)
    diagonal = tl.where(o_c[:, None] == o_c[None, :], loading * tl.maximum(trace / rank, 1.0), 0.0)

    for j in range(blocks):  # one block column of G, and Y = M_orthogonal M_parallel^T G^-T
        M_j = tl.load(p_keys + j * CHUNK * (V + K), mask=(j * CHUNK + o_c < rank)[:, None], other=0.0)
        block = _matmul(M_j, tl.trans(M_j)) + diagonal
        Y = _matmul(M_orthogonal, tl.trans(M_j))
        for c in range(j):
            G_jc = tl.load(p_factor + (j * R + c) * CHUNK)
            block -= _matmul(G_jc, tl.trans(G_jc))
            Y -= _matmul(tl.load(p_solution + c * CHUNK), tl.trans(G_jc))
        _, inverse = _inverse_cholesky(block, CHUNK)
        tl.store(p_factor + (j * R + j) * CHUNK, inverse)
        tl.store(p_solution + j * CHUNK, _matmul(Y, tl.trans(inverse)))
        for i in range(j + 1, blocks):
            M_i = tl.load(p_keys + i * CHUNK * (V + K), mask=(i * CHUNK + o_c < rank)[:, None], other=0.0)
            block = _matmul(M_i, tl.trans(M_j))
            for c in range(j):
                block -= _matmul(
                    tl.load(p_factor + (i * R + c) * CHUNK), tl.trans(tl.load(p_factor + (j * R + c) * CHUNK))
                )
            tl.store(p_factor + (i * R + j) * CHUNK, _matmul(block, tl.trans(inverse)))
        tl.debug_barrier()  # the next block column reads what this one stored
    for step in range(blocks):  # S = Y G^-1, from the last block back
        j = blocks - 1 - step
        S = tl.load(p_solution + j * CHUNK)
        for i in range(j + 1, blocks):
            S -= _matmul(tl.load(p_solution + i * CHUNK), tl.load(p_factor + (i * R + j) * CHUNK))
        S = _matmul(S, tl.load(p_factor + (j * R + j) * CHUNK))
        tl.debug_barrier()
        tl.store(p_solution + j * CHUNK, S)
        tl.debug_barrier()


@triton.jit
def _rebase_update_kernel(
    core,
    buffer,
    weights,
    core_decay,
    ranks,
    pairs,
    slots,
    n_slots,
    solutions,
    SLOTS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BUFFER: tl.constexpr,
    P: tl.constexpr,
    R: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Lines 17 to 23: W <- (W + Q S) N and U <- (M_parallel + M_orthogonal S) N, where N N^T = (I + S^T S)^-1.

    Any such N gives the same state and the same subspace. The paper factorises I + S^T S, as
    large as the rank. This takes N = I - S^T X S with X^T = (L + I)^-T L^-1 and the Cholesky
    factorisation I + S S^T = L L^T, only as large as the number of tokens, so that all rows
    change by a multiple of S: W <- W + S^T (Q - X^T (S W + S S^T Q)), and U likewise.
    """
    state = _state(pairs, slots, n_slots, SLOTS, HEADS)
    o_k, o_v, o_c, o_p = tl.arange(0, K), tl.arange(0, V), tl.arange(0, CHUNK), tl.arange(0, P)
    rank = tl.load(ranks + state)
    p_core = core + state * V * K
    p_buffer = buffer + state * BUFFER * (V + K)
    p_solution = solutions + tl.program_id(0).to(tl.int64) * P * R + o_p[:, None] * R

    outer = tl.zeros([P, P], dtype=tl.float32)
    S_W, S_U = tl.zeros([P, V], dtype=tl.float32), tl.zeros([P, K], dtype=tl.float32)
    for start in range(0, rank, CHUNK):
        index = start + o_c
        S = tl.load(p_solution + index[None, :], mask=(index < rank)[None, :], other=0.0)
        p_rows = p_core + index[:, None] * (V + K)
        outer += _matmul(S, tl.trans(S))
        S_W += _matmul(S, tl.load(p_rows + o_v[None, :], mask=(index < rank)[:, None], other=0.0))
        S_U += _matmul(S, tl.load(p_rows + V + o_k[None, :], mask=(index < rank)[:, None], other=0.0))

    diagonal = o_p[:, None] == o_p[None, :]
    identity = tl.where(diagonal, 1.0, 0.0)
    L, X = _inverse_cholesky(outer + identity, P)
    L += identity
    for step in range(P):  # X <- (L + I)^-T X, from the last row up
        is_j = o_p == P - 1 - step
        L_row = tl.sum(tl.where(is_j[:, None], L, 0.0), axis=0)
        X_row = tl.sum(tl.where(is_j[:, None], X, 0.0), axis=0) / tl.sum(tl.where(is_j, L_row, 0.0))
        X = tl.where(is_j[:, None], X_row[None, :], X - L_row[:, None] * X_row[None, :])

    p_tokens = p_buffer + o_p[:, None] * (V + K)
    Q, M_orthogonal = tl.load(p_tokens + o_v[None, :]), tl.load(p_tokens + V + o_k[None, :])
    Q -= _matmul(X, S_W + _matmul(outer, Q))
    M_orthogonal -= _matmul(X, S_U + _matmul(outer, M_orthogonal))
    for start in range(0, rank, CHUNK):
        index = start + o_c
        S = tl.load(p_solution + index[None, :], mask=(index < rank)[None, :], other=0.0)
        p_rows, used = p_core + index[:, None] * (V + K), (index < rank)[:, None]
        W, U = (
            tl.load(p_rows + o_v[None, :], mask=used, other=0.0),
            tl.load(p_rows + V + o_k[None, :], mask=used, other=0.0),
        )
        tl.store(p_rows + o_v[None, :], W + _matmul(tl.trans(S), Q), mask=used)
        tl.store(p_rows + V + o_k[None, :], U + _matmul(tl.trans(S), M_orthogonal), mask=used)

    # The newest tokens move to the front of the buffer, over tokens that are done with.
    o_new = tl.arange(0, BUFFER - P)
    p_weights = weights + state * BUFFER
    p_front, p_new = p_buffer + o_new[:, None] * (V + K), p_buffer + (P + o_new)[:, None] * (V + K)
    new_values, new_keys = tl.load(p_new + o_v[None, :]), tl.load(p_new + V + o_k[None, :])
    new_weights = tl.load(p_weights + P + o_new)
    tl.debug_barrier()
    tl.store(p_front + o_v[None, :], new_values)
    tl.store(p_front + V + o_k[None, :], new_keys)
    tl.store(p_weights + o_p, tl.zeros([P], dtype=tl.float32))
    tl.store(p_weights + P + o_new, tl.zeros([BUFFER - P], dtype=tl.float32))
    tl.debug_barrier()
    tl.store(p_weights + o_new, new_weights)
    tl.store(core_decay + state, 1.0)


@triton.jit
def _jacobi(X, Y, SWEEPS: tl.constexpr, N: tl.constexpr, NX: tl.constexpr, NY: tl.constexpr):
    """One-sided Jacobi SVD: rotate the `N` rows of `X` until they are orthogonal, and `Y` along with them."""
    o_n = tl.arange(0, N)
    first = o_n < N // 2
    # Round robin: the first row stays, the others move on by one.
    source = tl.where(o_n == 0, 0, tl.where(o_n == 1, N - 1, o_n - 1))
    x_source, y_source = tl.broadcast_to(source[:, None], N, NX), tl.broadcast_to(source[:, None], N, NY)
    for _ in range(SWEEPS * (N - 1)):
        partner = tl.flip(X, 0)
        energy = tl.sum(X * X, axis=1)
        overlap = tl.sum(X * partner, axis=1)
        gap = tl.flip(energy, 0) - energy
        slope = tl.where(first, gap, -gap) / (2.0 * overlap)
        tangent = tl.where(slope >= 0, 1.0, -1.0) / (tl.abs(slope) + tl.sqrt(1.0 + slope * slope))
        tangent = tl.where(overlap != 0, tangent, 0.0)
        cosine = 1.0 / tl.sqrt(1.0 + tangent * tangent)
        sine = tl.where(first, -1.0, 1.0) * cosine * tangent
        X = tl.gather(cosine[:, None] * X + sine[:, None] * partner, x_source, 0)
        Y = tl.gather(cosine[:, None] * Y + sine[:, None] * tl.flip(Y, 0), y_source, 0)
    return X, Y


@triton.jit
def _local_svd_kernel(
    core,
    buffer,
    weights,
    core_decay,
    ranks,
    pairs,
    slots,
    n_slots,
    sigmas,
    epsilon,
    negligible_length,
    SLOTS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    ACTIVE: tl.constexpr,
    BUFFER: tl.constexpr,
    M: tl.constexpr,
    F: tl.constexpr,
    MAX_RANK: tl.constexpr,
    SWEEPS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """SinkState's compaction: an SVD of the strongest rows and the buffer, merged with the untouched rest."""
    state = _state(pairs, slots, n_slots, SLOTS, HEADS)
    rank = tl.load(ranks + state)
    if rank >= 0:
        o_k, o_v, o_m, o_f = tl.arange(0, K), tl.arange(0, V), tl.arange(0, M), tl.arange(0, F)
        decay = tl.load(core_decay + state)
        p_core = core + state * V * K
        p_buffer = buffer + state * BUFFER * (V + K)
        # Rows 0 .. ACTIVE-1 are the strongest core rows, the rest is the buffer. With `left` and
        # `right` holding them, left^T right = Q_left^T C Q_right with a small core C, whose SVD
        # gives that of the product. The rows are loaded one at a time to save registers.
        Q_left, T_left = tl.zeros([M, V], dtype=tl.float32), tl.zeros([M, M], dtype=tl.float32)
        Q_right, T_right = tl.zeros([M, K], dtype=tl.float32), tl.zeros([M, M], dtype=tl.float32)
        for j in range(M):
            is_active, is_buffered = (j < ACTIVE) & (j < rank), j >= ACTIVE
            p_active, p_recent = p_core + j * (V + K), p_buffer + (j - ACTIVE) * (V + K)
            weight = tl.load(weights + state * BUFFER + j - ACTIVE, mask=is_buffered, other=0.0)
            left = tl.load(p_active + o_v, mask=is_active, other=0.0) * decay
            left += tl.load(p_recent + o_v, mask=is_buffered, other=0.0) * weight
            right = tl.load(p_active + V + o_k, mask=is_active, other=0.0)
            right += tl.load(p_recent + V + o_k, mask=is_buffered, other=0.0)
            Q_left, T_left = _add_row(Q_left, T_left, left, j, negligible_length, M)
            Q_right, T_right = _add_row(Q_right, T_right, right, j, negligible_length, M)
        C = _matmul(tl.trans(T_left), T_right)
        identity = tl.where(o_m[:, None] == o_m[None, :], 1.0, 0.0)
        U_sigma, rotation = _jacobi(tl.trans(C), identity, SWEEPS, M, M, M)
        new_left, new_right = _matmul(U_sigma, Q_left), _matmul(rotation, Q_right)
        new_sigma = tl.sqrt(tl.sum(U_sigma * U_sigma, axis=1))

        # Merge with the frozen rows in descending order and drop what falls below epsilon times
        # the largest. Both lists are sorted, except that the new rows come in any order.
        n_frozen = tl.maximum(rank - ACTIVE, 0)
        p_sigmas = sigmas + state * MAX_RANK
        frozen = o_f < n_frozen
        old_sigma = tl.load(p_sigmas + ACTIVE + o_f, mask=frozen, other=0.0) * decay
        threshold = epsilon * tl.maximum(tl.max(new_sigma, axis=0), tl.max(old_sigma, axis=0))
        keep_new, keep_old = (new_sigma >= threshold) & (new_sigma > 0), (old_sigma >= threshold) & frozen
        new_before_new = (new_sigma[None, :] > new_sigma[:, None]) | (
            (new_sigma[None, :] == new_sigma[:, None]) & (o_m[None, :] < o_m[:, None])
        )
        new_place = tl.sum((new_before_new & keep_new[None, :]).to(tl.int32), axis=1)
        new_place += tl.sum(((old_sigma[None, :] > new_sigma[:, None]) & keep_old[None, :]).to(tl.int32), axis=1)
        n_kept = tl.sum(keep_old.to(tl.int32), axis=0)  # the first ones, as they are sorted

        # Every frozen row moves by the number of new rows in front of it minus the ACTIVE ones that
        # were: first rows move up, later ones down. Moving up from the first row on and down
        # from the last row on never overwrites a row that is still to be moved; the barrier
        # makes sure of the same within a chunk.
        o_c = tl.arange(0, CHUNK)
        n_chunks = (n_kept + CHUNK - 1) // CHUNK
        for step in range(0, 2 * n_chunks):
            down = (step >= n_chunks).to(tl.int32)
            index = (down * (2 * n_chunks - 1 - step) + (1 - down) * step) * CHUNK + o_c
            sigma = tl.load(p_sigmas + ACTIVE + index, mask=index < n_kept, other=0.0) * decay
            place = index + tl.sum(((new_sigma[None, :] >= sigma[:, None]) & keep_new[None, :]).to(tl.int32), axis=1)
            moves = (index < n_kept) & (place < MAX_RANK) & ((place > ACTIVE + index).to(tl.int32) == down)
            p_from, p_to = p_core + (ACTIVE + index)[:, None] * (V + K), p_core + place[:, None] * (V + K)
            row_left = tl.load(p_from + o_v[None, :], mask=moves[:, None], other=0.0) * decay
            row_right = tl.load(p_from + V + o_k[None, :], mask=moves[:, None], other=0.0)
            tl.debug_barrier()
            tl.store(p_to + o_v[None, :], row_left, mask=moves[:, None])
            tl.store(p_to + V + o_k[None, :], row_right, mask=moves[:, None])
            tl.debug_barrier()

        keep_new &= new_place < MAX_RANK
        p_new = p_core + new_place[:, None] * (V + K)
        tl.store(p_new + o_v[None, :], new_left, mask=keep_new[:, None])
        tl.store(p_new + V + o_k[None, :], new_right, mask=keep_new[:, None])
        old_place = o_f + tl.sum(((new_sigma[None, :] >= old_sigma[:, None]) & keep_new[None, :]).to(tl.int32), axis=1)
        tl.store(p_sigmas + old_place, old_sigma, mask=keep_old & (old_place < MAX_RANK))
        tl.store(p_sigmas + new_place, new_sigma, mask=keep_new)
        new_rank = tl.minimum(n_kept + tl.sum(keep_new.to(tl.int32), axis=0), MAX_RANK)
        tl.store(ranks + state, new_rank)
        tl.store(core_decay + state, 1.0)
        tl.store(weights + state * BUFFER + o_m - ACTIVE, tl.zeros([M], dtype=tl.float32), mask=o_m >= ACTIVE)


@triton.jit
def _small_svd_kernel(
    core,
    buffer,
    weights,
    core_decay,
    ranks,
    pairs,
    slots,
    n_slots,
    sigmas,
    epsilon,
    scratch,
    SLOTS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    ACTIVE: tl.constexpr,
    BUFFER: tl.constexpr,
    M: tl.constexpr,
    F: tl.constexpr,
    MAX_RANK: tl.constexpr,
    SWEEPS: tl.constexpr,
    CHUNK: tl.constexpr,
    STRIP: tl.constexpr,
    OUT: tl.constexpr,
    BF16: tl.constexpr,
):
    """SinkState's compaction: an SVD of the strongest rows and the buffer, merged with the untouched rest.

    Like our own fold (`sglang_adaptive.delayed`), it works on the overlaps of the rows and reads and writes the
    rows themselves in strips. The new rows wait in `scratch` until the others have moved.
    """
    state = _state(pairs, slots, n_slots, SLOTS, HEADS)
    rank = tl.load(ranks + state)
    if rank >= 0:
        o_k, o_v, o_m, o_f = tl.arange(0, K), tl.arange(0, V), tl.arange(0, M), tl.arange(0, F)
        decay = tl.load(core_decay + state)
        p_core = core + state * V * K
        p_buffer = buffer + state * BUFFER * (V + K)
        # Rows 0 .. ACTIVE-1 are the strongest core rows, the rest is the buffer. With `left` = L_left Q_left and
        # `right` = L_right Q_right, left^T right = Q_left^T C Q_right with a small core C, whose SVD gives that of
        # the product. The ridge blurs directions below 0.1% of the strongest, a tenth of the threshold.
        is_active, is_buffered = (o_m < ACTIVE) & (o_m < rank), o_m >= ACTIVE
        weight = tl.load(weights + state * BUFFER + o_m - ACTIVE, mask=is_buffered, other=0.0)
        weight = tl.where(is_active, decay, weight)
        p_active, p_recent = p_core + o_m[:, None] * (V + K), p_buffer + (o_m - ACTIVE)[:, None] * (V + K)
        is_active, is_buffered, o_s = is_active[:, None], is_buffered[:, None], tl.arange(0, STRIP)[None, :]
        left_gram, right_gram = tl.zeros([M, M], dtype=tl.float32), tl.zeros([M, M], dtype=tl.float32)
        for start in range(0, V, STRIP):
            strip = tl.load(p_active + start + o_s, mask=is_active, other=0.0).to(tl.float32)
            strip += tl.load(p_recent + start + o_s, mask=is_buffered, other=0.0).to(tl.float32)
            left_gram += _matmul(strip, tl.trans(strip))
        for start in range(V, V + K, STRIP):
            strip = tl.load(p_active + start + o_s, mask=is_active, other=0.0).to(tl.float32)
            strip += tl.load(p_recent + start + o_s, mask=is_buffered, other=0.0).to(tl.float32)
            right_gram += _matmul(strip, tl.trans(strip))
        left_gram *= weight[:, None] * weight[None, :]
        diagonal = o_m[:, None] == o_m[None, :]
        left_size = tl.sum(tl.sum(tl.where(diagonal, left_gram, 0.0), axis=0), axis=0)
        right_size = tl.sum(tl.sum(tl.where(diagonal, right_gram, 0.0), axis=0), axis=0)
        L_left, to_left = _inverse_cholesky(left_gram + tl.where(diagonal, 1e-6 * left_size + 1e-30, 0.0), M)
        L_right, to_right = _inverse_cholesky(right_gram + tl.where(diagonal, 1e-6 * right_size + 1e-30, 0.0), M)
        C = _matmul(tl.trans(L_left), L_right)
        U_sigma, rotation = _jacobi(tl.trans(C), tl.where(diagonal, 1.0, 0.0), SWEEPS, M, M, M)
        to_left, to_right = _matmul(U_sigma, to_left) * weight[None, :], _matmul(rotation, to_right)
        p_scratch = scratch + tl.program_id(0).to(tl.int64) * M * (V + K) + o_m[:, None] * (V + K)
        o_out = tl.arange(0, OUT)[None, :]
        for start in range(0, V, OUT):
            strip = tl.load(p_active + start + o_out, mask=is_active, other=0.0).to(tl.float32)
            strip += tl.load(p_recent + start + o_out, mask=is_buffered, other=0.0).to(tl.float32)
            tl.store(p_scratch + start + o_out, _matmul(to_left, strip))
        for start in range(V, V + K, OUT):
            strip = tl.load(p_active + start + o_out, mask=is_active, other=0.0).to(tl.float32)
            strip += tl.load(p_recent + start + o_out, mask=is_buffered, other=0.0).to(tl.float32)
            tl.store(p_scratch + start + o_out, _matmul(to_right, strip))
        seed = (left_size + decay).to(tl.int32, bitcast=True)
        new_sigma = tl.sqrt(tl.sum(U_sigma * U_sigma, axis=1))

        # Merge with the frozen rows in descending order and drop what falls below epsilon times
        # the largest. Both lists are sorted, except that the new rows come in any order.
        n_frozen = tl.maximum(rank - ACTIVE, 0)
        p_sigmas = sigmas + state * MAX_RANK
        frozen = o_f < n_frozen
        old_sigma = tl.load(p_sigmas + ACTIVE + o_f, mask=frozen, other=0.0) * decay
        threshold = epsilon * tl.maximum(tl.max(new_sigma, axis=0), tl.max(old_sigma, axis=0))
        keep_new, keep_old = (new_sigma >= threshold) & (new_sigma > 0), (old_sigma >= threshold) & frozen
        new_before_new = (new_sigma[None, :] > new_sigma[:, None]) | (
            (new_sigma[None, :] == new_sigma[:, None]) & (o_m[None, :] < o_m[:, None])
        )
        new_place = tl.sum((new_before_new & keep_new[None, :]).to(tl.int32), axis=1)
        new_place += tl.sum(((old_sigma[None, :] > new_sigma[:, None]) & keep_old[None, :]).to(tl.int32), axis=1)
        n_kept = tl.sum(keep_old.to(tl.int32), axis=0)  # the first ones, as they are sorted

        # Every frozen row moves by the number of new rows in front of it minus the ACTIVE ones that
        # were: first rows move up, later ones down. Moving up from the first row on and down
        # from the last row on never overwrites a row that is still to be moved; the barrier
        # makes sure of the same within a chunk.
        o_c = tl.arange(0, CHUNK)
        n_chunks = (n_kept + CHUNK - 1) // CHUNK
        for step in range(0, 2 * n_chunks):
            down = (step >= n_chunks).to(tl.int32)
            index = (down * (2 * n_chunks - 1 - step) + (1 - down) * step) * CHUNK + o_c
            sigma = tl.load(p_sigmas + ACTIVE + index, mask=index < n_kept, other=0.0) * decay
            place = index + tl.sum(((new_sigma[None, :] >= sigma[:, None]) & keep_new[None, :]).to(tl.int32), axis=1)
            moves = (index < n_kept) & (place < MAX_RANK) & ((place > ACTIVE + index).to(tl.int32) == down)
            p_from, p_to = p_core + (ACTIVE + index)[:, None] * (V + K), p_core + place[:, None] * (V + K)
            row_left = tl.load(p_from + o_v[None, :], mask=moves[:, None], other=0.0).to(tl.float32) * decay
            row_right = tl.load(p_from + V + o_k[None, :], mask=moves[:, None], other=0.0)
            tl.debug_barrier()
            if BF16:  # to the nearest number, a decay close to 1 would never change anything
                tl.store(p_to + o_v[None, :], _round_randomly(row_left, seed), mask=moves[:, None])
            else:
                tl.store(p_to + o_v[None, :], row_left, mask=moves[:, None])
            tl.store(p_to + V + o_k[None, :], row_right, mask=moves[:, None])
            tl.debug_barrier()

        keep_new &= new_place < MAX_RANK
        p_new, o_row = p_core + new_place[:, None] * (V + K), tl.arange(0, 32)[None, :]
        for start in range(0, V + K, 32):
            tl.store(p_new + start + o_row, tl.load(p_scratch + start + o_row), mask=keep_new[:, None])
        old_place = o_f + tl.sum(((new_sigma[None, :] >= old_sigma[:, None]) & keep_new[None, :]).to(tl.int32), axis=1)
        tl.store(p_sigmas + old_place, old_sigma, mask=keep_old & (old_place < MAX_RANK))
        tl.store(p_sigmas + new_place, new_sigma, mask=keep_new)
        new_rank = tl.minimum(n_kept + tl.sum(keep_new.to(tl.int32), axis=0), MAX_RANK)
        tl.store(ranks + state, new_rank)
        tl.store(core_decay + state, 1.0)
        tl.store(weights + state * BUFFER + o_m - ACTIVE, tl.zeros([M], dtype=tl.float32), mask=o_m >= ACTIVE)


NEGLIGIBLE = (10 * torch.finfo(torch.float32).eps) ** 0.5  # rounding of a Gram matrix, as a length


def _launch(kernel, states, pairs, slots, *arguments, num_warps: int = 4, **constants):
    core, buffer, *_ = states
    _, n_slots, heads, value_dim, key_dim = core.shape
    if len(pairs) and len(slots):
        kernel[(len(pairs) * len(slots),)](
            *states,
            pairs,
            slots,
            len(slots),
            *arguments,
            SLOTS=n_slots,
            HEADS=heads,
            K=key_dim,
            V=value_dim,
            BUFFER=buffer.shape[-2],
            num_warps=num_warps,
            **constants,
        )


FOLD_WARPS = 1


def fold_dense(states, pairs, slots) -> None:
    """Add the buffered tokens to the dense states among `pairs` x `slots` and empty their buffer.

    `states` is `(core, buffer, weights, core_decay, ranks)` with `[layers, slots, heads]` leading;
    `pairs` lists `layer * heads + head`.
    """
    # Triton multiplies matrices only along 16 or more elements.
    rows = max(16, triton.next_power_of_2(states[1].shape[-2]))
    _launch(
        _fold_dense_kernel, states, pairs, slots, B=rows, BF16=states[0].dtype == torch.bfloat16, num_warps=FOLD_WARPS
    )


PROJECT_WARPS, SOLVE_WARPS, UPDATE_WARPS = 1, 1, 2


def rebase(states, pairs, slots, loading: float = 1e-4) -> None:
    """Fold the oldest 16 buffered tokens into the low-rank heads `pairs`."""
    core, buffer, *_ = states
    tokens, max_rank = 16, core.shape[-1] // 2
    carried = buffer.shape[-2] - tokens
    assert triton.next_power_of_2(carried) == carried
    solutions = core.new_empty(len(pairs) * len(slots), tokens, max_rank)
    factors = core.new_empty(len(pairs) * len(slots), max_rank, max_rank)
    sizes = {"P": tokens, "CHUNK": 16}
    _launch(_rebase_project_kernel, states, pairs, slots, NEGLIGIBLE, num_warps=PROJECT_WARPS, **sizes)
    sizes["R"] = max_rank
    _launch(_rebase_solve_kernel, states, pairs, slots, solutions, factors, loading, num_warps=SOLVE_WARPS, **sizes)
    _launch(_rebase_update_kernel, states, pairs, slots, solutions, num_warps=UPDATE_WARPS, **sizes)


SVD_WARPS = 1
SMALL_SVD = True  # False: the first version, which holds whole rows in registers


def local_svd(states, sigmas, pairs, slots, epsilon: float, active: int = 8, sweeps: int = 4) -> None:
    """Compact the low-rank states among `pairs` x `slots`: SVD of the `active` strongest rows and the buffer.

    `sigmas` `[layers, slots, heads, max_rank]` holds the singular values of the core rows as of
    the last compaction (without the decay since then), strongest first.
    """
    max_rank = states[0].shape[-1] // 2
    assert sigmas.shape[-1] == max_rank
    if SMALL_SVD:
        core, buffer, *_ = states
        rows = buffer.shape[-2] + active
        scratch = sigmas.new_empty(len(pairs) * len(slots), rows, buffer.shape[-1])
        sizes = dict(ACTIVE=active, M=rows, F=max_rank, MAX_RANK=max_rank, SWEEPS=sweeps, CHUNK=8, STRIP=8)
        sizes |= dict(OUT=32 if rows <= 16 else 16, BF16=core.dtype == torch.bfloat16, num_warps=SVD_WARPS)
        _launch(_small_svd_kernel, states, pairs, slots, sigmas, epsilon, scratch, **sizes)
        return
    _launch(
        _local_svd_kernel,
        states,
        pairs,
        slots,
        sigmas,
        epsilon,
        NEGLIGIBLE,
        ACTIVE=active,
        M=states[1].shape[-2] + active,
        F=max_rank,
        MAX_RANK=max_rank,
        SWEEPS=sweeps,
        CHUNK=8,
        num_warps=SVD_WARPS,
    )


@triton.jit
def _svd_rows_kernel(left, right, out, sigma, N: tl.constexpr, V: tl.constexpr, K: tl.constexpr, SWEEPS: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    o_n, o_v, o_k = tl.arange(0, N), tl.arange(0, V), tl.arange(0, K)
    X = tl.load(left + pid * V * N + o_v[None, :] * N + o_n[:, None])
    Y = tl.load(right + pid * K * N + o_k[None, :] * N + o_n[:, None])
    X, Y = _jacobi(X, Y, SWEEPS, N, V, K)
    lengths = tl.sqrt(tl.sum(X * X, axis=1))
    before = (lengths[None, :] > lengths[:, None]) | (
        (lengths[None, :] == lengths[:, None]) & (o_n[None, :] < o_n[:, None])
    )
    place = tl.sum(before.to(tl.int32), axis=1)
    p_rows = out + (pid * N + place)[:, None] * (V + K)
    tl.store(p_rows + o_v[None, :], X)
    tl.store(p_rows + V + o_k[None, :], Y)
    tl.store(sigma + pid * N + place, lengths)


def svd_rows(left: torch.Tensor, right: torch.Tensor, sweeps: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn factors `left @ right.T` (`right` orthonormal, `[..., dim, n]`) into singular directions.

    Returns rows `[..., n, value_dim + key_dim]` of `sigma * u` followed by `v`, strongest first,
    and the singular values `[..., n]`.
    """
    *leading, value_dim, n = left.shape
    key_dim = right.shape[-2]
    left, right = left.contiguous(), right.contiguous()
    rows = left.new_empty(*leading, n, value_dim + key_dim)
    sigma = left.new_empty(*leading, n)
    _svd_rows_kernel[(sigma.numel() // n,)](
        left, right, rows, sigma, N=n, V=value_dim, K=key_dim, SWEEPS=sweeps, num_warps=16 if n > 32 else 4
    )
    return rows, sigma
