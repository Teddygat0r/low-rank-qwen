"""Fused Triton kernels for factored states: the per-token step and the Gram-Schmidt pass.

Both compute exactly what `lowrank_qwen.adaptive` defines in plain PyTorch. They exist for
speed only: every (request, head) pair is one program that loads its data once, works in
registers and stores once. As separate PyTorch operations the same work reads and writes the
factors dozens of times per token, which costs more than the dense kernel it replaces, and a
Gram-Schmidt pass takes a few hundred tiny operations.
"""

import torch
import triton
import triton.language as tl

from lowrank_qwen import adaptive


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
    scale,
    negligible_length,
    KEY_HEADS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    R: tl.constexpr,
    ROTATE: tl.constexpr,
):
    i_request, i_head = tl.program_id(0) // HEADS, tl.program_id(0) % HEADS
    i_key_head = i_head // (HEADS // KEY_HEADS)
    o_k, o_v, o_r = tl.arange(0, K), tl.arange(0, V), tl.arange(0, R)

    # SGLang pads a decode batch up to a fixed size with requests whose slot is -1.
    slot = tl.load(slots + i_request).to(tl.int64)
    if slot >= 0:
        # Inputs of this request and head; keys and queries are normalised like in the dense kernel.
        # A row of `mixed` is [queries of all key heads | keys of all key heads | values of all heads].
        row = mixed + i_request * (2 * KEY_HEADS * K + HEADS * V)
        query = tl.load(row + i_key_head * K + o_k).to(tl.float32)
        key = tl.load(row + (KEY_HEADS + i_key_head) * K + o_k).to(tl.float32)
        value = tl.load(row + 2 * KEY_HEADS * K + i_head * V + o_v).to(tl.float32)
        query = query / tl.sqrt(tl.sum(query * query) + 1e-6) * scale
        key = key / tl.sqrt(tl.sum(key * key) + 1e-6)

        # Gates: decay = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b).
        x = tl.load(a + i_request * HEADS + i_head).to(tl.float32) + tl.load(dt_bias + i_head).to(tl.float32)
        softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        decay = tl.exp(-tl.exp(tl.load(A_log + i_head).to(tl.float32)) * softplus)
        beta = 1.0 / (1.0 + tl.exp(-tl.load(b + i_request * HEADS + i_head).to(tl.float32)))

        # A slot holds `left` [V, R] followed by `right` [K, R].
        p_left = states + (slot * HEADS + i_head) * (V + K) * R + o_v[:, None] * R + o_r[None, :]
        p_right = states + ((slot * HEADS + i_head) * (V + K) + V) * R + o_k[:, None] * R + o_r[None, :]
        left = tl.load(p_left) * decay
        right = tl.load(p_right)

        # `adaptive.step`: read, and write the part of the key that lies inside the basis.
        coordinates = tl.sum(right * key[:, None], axis=0)
        write = beta * (value - tl.sum(left * coordinates[None, :], axis=1))
        read = tl.sum(right * query[:, None], axis=0)
        output = tl.sum(left * read[None, :], axis=1) + write * tl.sum(key * query)
        tl.store(out + (i_request * HEADS + i_head) * V + o_v, output.to(out.dtype.element_ty))

        left += write[:, None] * coordinates[None, :]
        outside = key - tl.sum(right * coordinates[None, :], axis=1)
        length = tl.sqrt(tl.sum(outside * outside))
        fresh = tl.where(length > negligible_length, 1.0, 0.0)
        new_left = write * (length * fresh)
        new_right = outside * (fresh / tl.maximum(length, 1e-30))

        if ROTATE:
            # `adaptive._rotate_pairs`: column i is rotated against column R - 1 - i.
            first = o_r < R // 2
            partner_left = tl.flip(left, 1)
            energy = tl.sum(left * left, axis=0)
            overlap = tl.sum(left * partner_left, axis=0)
            gap = tl.flip(energy, 0) - energy
            slope = tl.where(first, gap, -gap) / (2.0 * overlap)  # as seen from the pair's first column
            tangent = tl.where(slope >= 0, 1.0, -1.0) / (tl.abs(slope) + tl.sqrt(1.0 + slope * slope))
            tangent = tl.where(overlap != 0, tangent, 0.0)
            cosine = 1.0 / tl.sqrt(1.0 + tangent * tangent)
            sine = tl.where(first, -1.0, 1.0) * cosine * tangent
            left = cosine[None, :] * left + sine[None, :] * partner_left
            right = cosine[None, :] * right + sine[None, :] * tl.flip(right, 1)

        # `adaptive._replace_weakest_column`.
        energy = tl.sum(left * left, axis=0)
        weakest = tl.argmin(energy, axis=0)
        swap = (o_r == weakest) & (tl.sum(new_left * new_left) > tl.min(energy, axis=0))
        left = tl.where(swap[None, :], new_left[:, None], left)
        right = tl.where(swap[None, :], new_right[:, None], right)

        if ROTATE:
            # `adaptive._rotate_then_replace`: the first column stays, the others move on by one.
            # The columns are shuffled in registers and stored in place; storing them at
            # shifted addresses instead makes the kernel several times slower.
            source = tl.where(o_r == 0, 0, tl.where(o_r == 1, R - 1, o_r - 1))
            left = tl.gather(left, tl.broadcast_to(source[None, :], V, R), 1)
            right = tl.gather(right, tl.broadcast_to(source[None, :], K, R), 1)
        tl.store(p_left, left)
        tl.store(p_right, right)
    else:
        tl.store(out + (i_request * HEADS + i_head) * V + o_v, tl.zeros([V], dtype=out.dtype.element_ty))


# Threads per program, divided by 32. With the fewest the GPU holds the most programs at once, which
# hides the time they spend waiting for memory: 15% faster than Triton's default of 4.
STEP_WARPS = 1


def step(mixed, a, b, A_log, dt_bias, states, slots, out, key_heads: int, rule: str) -> None:
    """Advance the factored states of a batch of requests by one token, in place.

    Fuses the gating, the key/query normalisation (as SGLang's dense decode kernel does) and
    `adaptive.step` with the `greedy` or `rotate` rule. Inputs and `out` are those of
    `sglang_states.StateStore.decode`; `states` is one layer's float32 pool
    `[slots, heads, value_dim + key_dim, rank]`.
    """
    assert rule in ("greedy", "rotate"), f"no fused kernel for rule {rule!r}"
    requests, heads, value_dim = out.shape
    rank, key_dim = states.shape[-1], states.shape[-2] - value_dim
    sizes = (key_dim, value_dim, rank)
    assert all(size & (size - 1) == 0 for size in sizes), f"sizes must be powers of two, got {sizes}"
    assert states.dtype == torch.float32 and states.shape[1] == heads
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
        key_dim**-0.5,
        adaptive.negligible(states) ** 0.5,
        KEY_HEADS=key_heads,
        HEADS=heads,
        K=key_dim,
        V=value_dim,
        R=rank,
        ROTATE=rule == "rotate",
        num_warps=STEP_WARPS,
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
    """`adaptive._orthonormal` for float32 `[..., n, m]` with power-of-two `n` and `m`, in one kernel."""
    n, m = columns.shape[-2:]
    assert columns.dtype == torch.float32 and n & (n - 1) == 0 and m & (m - 1) == 0, (columns.dtype, n, m)
    columns = columns.contiguous()
    basis = torch.empty_like(columns)
    _gram_schmidt_kernel[(columns.numel() // (n * m),)](columns, basis, adaptive.negligible(columns) ** 0.5, N=n, M=m)
    return basis
