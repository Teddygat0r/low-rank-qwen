// Which directions of a state to keep: the small matrices of a fold, on one warp.
//
// The state is `sum_n left_n right_n^T` over N = R + P <= 16 rows. What to keep depends only on the overlaps
// `GA = left left^T` and `GB = right right^T`. A choice is R rows of coefficients X: the kept part of the state is its
// projection on the span of `X right`. The best X spans the R strongest left eigenvectors of K = GB GA.
//
//   1. Gaussian elimination on K, R steps, each on the largest diagonal entry left ("pivot"). It finds R rows that
//      span the state well, and Z with X = [1, Z] (the 1 at the pivots): one step of subspace iteration from there.
//   2. More steps of subspace iteration, Z <- Z + N Z S, by doubling: ROUNDS rounds make 2^ROUNDS steps.
//      They only improve the choice, so 11-bit products (TF32) will do.
//   3. Make `X right` orthonormal (Cholesky): `to_right`. With these rows `to_left = to_right GB`.
//
// This is the subspace that dropping the weakest direction again and again leads to, and at least as close to
// the best one as the Triton kernel's `_drop_weakest`, in a quarter of the operations.
#pragma once
#include "warp.h"

constexpr float NEGLIGIBLE = 1.1920929e-06f;  // `adaptive.negligible`: the precision of a Gram matrix
constexpr int ROUNDS = 3;

// A symmetric [16, 16] matrix as the tensor cores return it: rows g and g + 8, columns 2 l, 2 l + 1, 2 l + 8, 2 l + 9.
struct Gram {
    float at[2][4];
};

// An [8, 8] matrix: row g, columns 2 l and 2 l + 1. Products need the transpose of the second factor.
struct Small {
    float x, y;
};

FN Small operator+(Small a, Small b) { return {a.x + b.x, a.y + b.y}; }
FN Small operator*(float a, Small b) { return {a * b.x, a * b.y}; }

// `start + a b`, in TF32
FN Small multiply(Small a, Small b_transposed, Small start = {0, 0}) {
    float c[4] = {start.x, start.y, 0, 0};
    mma_tf32(c, a.x, 0, a.y, 0, b_transposed.x, b_transposed.y);
    return {c[0], c[1]};
}

// `start - a b` with 22 bits of `a` and `b`
FN Small subtract_product(Small start, Small a, Small b_transposed) {
    Small a1 = {leading(a.x), leading(a.y)}, b1 = {leading(b_transposed.x), leading(b_transposed.y)};
    Small a2 = {a.x - a1.x, a.y - a1.y}, b2 = {b_transposed.x - b1.x, b_transposed.y - b1.y};
    float c[4] = {start.x, start.y, 0, 0};
    mma_tf32(c, -a1.x, -a2.x, -a1.y, -a2.y, b1.x, b1.y);
    mma_tf32(c, -a1.x, -a2.x, -a1.y, -a2.y, b2.x, b2.y);
    return {c[0] + c[2], c[1] + c[3]};
}

// Shared memory of a cut.
struct CutSpace {
    float K[16][16];
    float solved[2][16][8], factor[2][16][8];  // [columns of U, rows of L][place][step]
    float X[16][8], Y[16][8];                  // [row of the state][kept row]
    float M[8][8], least[8];
    int row_at[16];  // the pivots, then the other rows
};

// `to[side][n][r]`: how much of row n goes into kept row r.
template <int R, int P, bool STRONGEST_FIRST>
FN void cut(CutSpace& sm, Gram GA, const Gram& GB, float (&to)[2][16][8], int t) {
    const int g = t >> 2, l = t & 3;
    const int side = t >> 4, me = t & 15;

    // Relative to the largest row.
    float largest = 0;
    if (l == g >> 1) largest = g & 1 ? fmaxf(GA.at[0][1], GA.at[1][3]) : fmaxf(GA.at[0][0], GA.at[1][2]);
    const float scale = reciprocal(real(__reduce_max_sync(ALL, bits(fmaxf(largest, 1e-30f)))));
    Gram GA1, GA2, GB1, GB2;
    UNROLL for (int s = 0; s < 2; s++)
        UNROLL for (int c = 0; c < 4; c++) {
            const float a = GA.at[s][c] * scale, b = GB.at[s][c];
            GA1.at[s][c] = leading(a), GA2.at[s][c] = a - GA1.at[s][c];
            GB1.at[s][c] = leading(b), GB2.at[s][c] = b - GB1.at[s][c];
        }

    // K = GB GA with 22 bits of both.
    UNROLL for (int half = 0; half < 2; half++) {
        float c[4] = {0, 0, 0, 0};
        UNROLL for (int k = 0; k < 4; k += 2) {
            mma_tf32(c, GB2.at[0][k], GB2.at[1][k], GB2.at[0][k + 1], GB2.at[1][k + 1], GA1.at[half][k],
                     GA1.at[half][k + 1]);
            mma_tf32(c, GB1.at[0][k], GB1.at[1][k], GB1.at[0][k + 1], GB1.at[1][k + 1], GA2.at[half][k],
                     GA2.at[half][k + 1]);
        }
        UNROLL for (int k = 0; k < 4; k += 2)
            mma_tf32(c, GB1.at[0][k], GB1.at[1][k], GB1.at[0][k + 1], GB1.at[1][k + 1], GA1.at[half][k],
                     GA1.at[half][k + 1]);
        *(float2*)&sm.K[g][8 * half + 2 * l] = {c[0], c[1]};
        *(float2*)&sm.K[g + 8][8 * half + 2 * l] = {c[2], c[3]};
    }
    __syncwarp();

    // 1. K = L U on the pivots, U with ones on its diagonal. The first 16 threads each hold a column of U, the others a
    // row of L. Rows of the state that do not exist (`padding`) take the places of the pivots R to 7.
    const bool padding = me >= R + P && me < R + P + 8 - R;
    int step = padding ? me - P : -1;
    float f[8] = {0, 0, 0, 0, 0, 0, 0, 0}, inverse[8];
    int pivot[8];
    float diagonal = sm.K[me][me], least_pivot;
    const float* line = side ? &sm.K[me][0] : &sm.K[0][me];
    UNROLL for (int k = 0; k < R; k++) {
        const u32 key = step < 0 ? (bits(fmaxf(diagonal, 0.f)) & ~31u) | 16 | me : 0;
        const int p = __reduce_max_sync(ALL, key) & 15;
        const int other = p + (side ? 0 : 16);
        float x = side ? line[p] : line[16 * p];
        UNROLL for (int s = 0; s < k; s++) x -= __shfl_sync(ALL, f[s], other) * f[s];
        const float size = __shfl_sync(ALL, x, p);
        pivot[k] = p;
        if (k == 0) least_pivot = NEGLIGIBLE * fmaxf(size, 1.f);
        inverse[k] = size > least_pivot ? reciprocal(size) : 0.f;
        f[k] = side ? x : x * inverse[k];
        diagonal -= f[k] * __shfl_sync(ALL, f[k], t ^ 16);
        if (me == p) step = k;
    }

    // Solve with L and U on the pivots: `U^-1` and `U^-1 U_others` = Z, `L^-1` and `L_others L^-1`.
    float x[8];
    UNROLL for (int k = 0; k < 8; k++) x[k] = step < 0 ? f[k] : (k == step && k < R ? 1.f : 0.f);
    UNROLL for (int k = R - 1; k >= 0; k--) {
        if (side) x[k] *= inverse[k];
        UNROLL for (int s = 0; s < k; s++) x[s] -= __shfl_sync(ALL, f[s], pivot[k] + 16 * side) * x[k];
    }
    const u32 others = __reduce_or_sync(ALL, step < 0 ? 1u << me : 0u);
    const int place = step < 0 ? 8 + __popc(others & ((1u << me) - 1)) : step;
    if (!side) sm.row_at[place] = me;
    UNROLL for (int k = 0; k < 8; k += 4) {
        *(float4*)&sm.solved[side][place][k] = {x[k], x[k + 1], x[k + 2], x[k + 3]};
        *(float4*)&sm.factor[side][place][k] = {f[k], f[k + 1], f[k + 2], f[k + 3]};
    }
    __syncwarp();

    // 2. In the order of the places from here on.
    const int c0 = 2 * l, c1 = 2 * l + 1;
    const Small one = {g == c0 ? 1.f : 0.f, g == c1 ? 1.f : 0.f};
    const int other_g = sm.row_at[8 + g], other_0 = sm.row_at[8 + c0], other_1 = sm.row_at[8 + c1];
    Small Z = {sm.solved[0][8 + c0][g], sm.solved[0][8 + c1][g]};
    {
        const Small U_inverse = {sm.solved[0][c0][g], sm.solved[0][c1][g]};
        const Small L_inverse_t = {sm.solved[1][c0][g], sm.solved[1][c1][g]};
        const Small W_t = {sm.solved[1][8 + c0][g], sm.solved[1][8 + c1][g]};
        const float2 L = *(float2*)&sm.factor[1][8 + g][c0], U_t = *(float2*)&sm.factor[0][8 + g][c0];
        // What the pivots leave of K, and (1 + Z W)^-1 by Newton's method.
        Small S = subtract_product({sm.K[other_g][other_0], sm.K[other_g][other_1]}, {L.x, L.y}, {U_t.x, U_t.y});
        Small S_t = subtract_product({sm.K[other_0][other_g], sm.K[other_1][other_g]}, {U_t.x, U_t.y}, {L.x, L.y});
        const Small minus = multiply({-Z.x, -Z.y}, W_t, -1.f * one), minus_t = multiply({-W_t.x, -W_t.y}, Z, -1.f * one);
        // It starts from 1 / (1 + trace of Z W). The trace is an integer sum in units of 2^-12, with 3072 = 1.5 * 2^11.
        const float mine = fminf(fmaxf((-minus.x - 1) * one.x + (-minus.y - 1) * one.y, 0.f), 500.f);
        const u32 sum = __reduce_add_sync(ALL, bits(mine + 3072.f)) - 32 * bits(3072.f);
        const float start = reciprocal(1 + (float)(int)sum * (1.f / 4096));
        Small Y = 2 * start * one + start * start * minus, Y_t = 2 * start * one + start * start * minus_t;
        UNROLL for (int k = 0; k < 3; k++) {
            const Small E = multiply(minus, Y_t, 2.f * one), E_t = multiply(Y_t, minus, 2.f * one);
            const Small Y_next = multiply(Y, E_t);
            Y_t = multiply(E_t, Y), Y = Y_next;
        }
        const Small inverse = multiply(U_inverse, L_inverse_t);
        Small N = multiply(inverse, Y_t), N_t = multiply(Y_t, inverse);
        UNROLL for (int k = 0; k < ROUNDS; k++) {
            const Small change = multiply(N, multiply(S_t, Z));
            // A huge change means that the pivots were a poor choice. It has the right direction, but would leave X
            // without precision.
            const float size = real(__reduce_max_sync(ALL, bits(fmaxf(fabsf(change.x), fabsf(change.y)))));
            const float limit = size < 2 ? 1.f : 2 * reciprocal(size);
            if (size < 1e18f) Z = Z + limit * change;
            if (k + 1 < ROUNDS) {
                const Small N_next = multiply(N, N_t), S_next = multiply(S, S_t);
                N_t = multiply(N_t, N), S_t = multiply(S_t, S), N = N_next, S = S_next;
            }
        }
    }

    // 3. X by the rows of the state, in numbers that TF32 holds exactly.
    sm.X[sm.row_at[c0]][g] = one.x, sm.X[sm.row_at[c1]][g] = one.y;
    sm.X[other_0][g] = leading(Z.x), sm.X[other_1][g] = leading(Z.y);
    __syncwarp();
    if (STRONGEST_FIRST) {  // or close to it: a step of the power iteration from the first pivot
        if (!side) sm.X[me][0] = leading(f[0]);
        __syncwarp();
    }
    const int column[4] = {c0, c1, c0 + 8, c1 + 8};
    float row_x[4], row_y[4], c[4] = {0, 0, 0, 0};
    UNROLL for (int k = 0; k < 4; k++) row_x[k] = sm.X[column[k]][g];
    UNROLL for (int k = 0; k < 4; k += 2)
        mma_tf32(c, GB2.at[0][k], GB2.at[1][k], GB2.at[0][k + 1], GB2.at[1][k + 1], row_x[k], row_x[k + 1]);
    UNROLL for (int k = 0; k < 4; k += 2)
        mma_tf32(c, GB1.at[0][k], GB1.at[1][k], GB1.at[0][k + 1], GB1.at[1][k + 1], row_x[k], row_x[k + 1]);
    *(float2*)&sm.Y[g][c0] = {c[0], c[1]};
    *(float2*)&sm.Y[g + 8][c0] = {c[2], c[3]};
    __syncwarp();
    // M = X GB X^T, the overlaps of the rows `X right`.
    UNROLL for (int k = 0; k < 4; k++) row_y[k] = sm.Y[column[k]][g], c[k] = 0;
    UNROLL for (int k = 0; k < 4; k += 2) {
        const float y0 = leading(row_y[k]), y1 = leading(row_y[k + 1]);
        mma_tf32(c, y0, row_y[k] - y0, y1, row_y[k + 1] - y1, row_x[k], row_x[k + 1]);
    }
    *(float2*)&sm.M[g][c0] = {c[0] + c[2], c[1] + c[3]};
    // A row may be a mix of others, or empty. What rounding leaves of it is relative to its coefficients.
    float square = row_x[0] * row_x[0] + row_x[1] * row_x[1] + row_x[2] * row_x[2] + row_x[3] * row_x[3];
    square += __shfl_sync(ALL, square, t ^ 1);
    square += __shfl_sync(ALL, square, t ^ 2);
    if (l == 0) sm.least[g] = 4 * NEGLIGIBLE * square + 1e-30f;
    __syncwarp();

    // Forward substitution on the columns of M (`m`) and those of X and Y (`v`).
    float m[8], v[8];
    const float* from = side ? sm.X[me] : sm.Y[me];
    UNROLL for (int k = 0; k < R; k++) m[k] = sm.M[t & 7][k], v[k] = from[k];
    const float least = sm.least[t & 7];
    UNROLL for (int k = 0; k < R; k++) {
        UNROLL for (int s = 0; s < k; s++) {
            const float u = __shfl_sync(ALL, m[s], k);
            m[k] -= u * m[s], v[k] -= u * v[s];
        }
        const float root = __shfl_sync(ALL, reciprocal_root(fmaxf(m[k], least)), k);
        m[k] *= root, v[k] *= root;
    }
    UNROLL for (int k = 0; k < R; k++) to[side][me][k] = v[k];
    __syncwarp();
}
