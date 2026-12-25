// Which directions of a state to keep: the small matrices of a fold, on one warp.
//
// The state is `sum_n left_n right_n^T` over N = R + P <= 16 rows. What to keep depends only on the overlaps
// `GA = left left^T` and `GB = right right^T`. A choice is R rows of coefficients X: the kept part of the state is its
// projection on the span of `X right`. The best X spans the R strongest left eigenvectors of K = GB GA.
//
//   1. Gaussian elimination on K, R steps, each on the largest diagonal entry left ("pivot"). It finds R rows that
//      span the state well, and Z with X = [1, Z] (the 1 at the pivots): one step of subspace iteration from there.
//   2. More steps of subspace iteration, Z <- Z + N Z S, by doubling: ROUNDS rounds make 2^ROUNDS steps.
//      They only improve the choice, so 11-bit products (f16) will do.
//   3. Make `X right` orthonormal (Cholesky): `to_right`. With these rows `to_left = to_right GB`.
//
// The Triton kernel drops the weakest direction again and again instead (`_drop_weakest`). On states like real ones this
// loses less, mostly in bfloat16. Where the state fits its rank already, the 11 bits of X can cost a little more.
#pragma once
#include "half.h"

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

// `start - a b` with 22 bits of `a` and `b`
FN Small subtract_product(Small start, Small a, Small b_transposed) {
    Small a1 = {leading(a.x), leading(a.y)}, b1 = {leading(b_transposed.x), leading(b_transposed.y)};
    Small a2 = {a.x - a1.x, a.y - a1.y}, b2 = {b_transposed.x - b1.x, b_transposed.y - b1.y};
    float c[4] = {start.x, start.y, 0, 0};
    mma_tf32(c, -a1.x, -a2.x, -a1.y, -a2.y, b1.x, b1.y);
    mma_tf32(c, -a1.x, -a2.x, -a1.y, -a2.y, b2.x, b2.y);
    return {c[0] + c[2], c[1] + c[3]};
}

// The same in f16, `start + a b`: both numbers in one register.
FN u32 multiply(u32 a, u32 b_transposed, u32 start = 0) {
    u32 unused = 0;
    mma_f16(start, unused, a, 0, b_transposed);
    return start;
}

// Shared memory of a cut. The layouts keep the threads of an access in different banks.
struct alignas(16) CutSpace {
    float K[16][18];
    float solved[2][2][16][4], factor[2][2][16][4];  // [step / 4][columns of U, rows of L][place][step % 4]
    float XY[2][2][16][4];                           // [kept row / 4][Y, X][row of the state][kept row % 4]
    float M[8][8], least[8];
    int row_at[16];  // the pivots, then the other rows
    FN float& at(float (&a)[2][2][16][4], int side, int row, int k) { return a[k >> 2][side][row][k & 3]; }
};
using Coefficients = float[8][2][16];  // [r][side][n]: how much of row n goes into kept row r

template <int R, int P, bool STRONGEST_FIRST>
FN void cut(CutSpace& sm, Gram GA, const Gram& GB, Coefficients& to, int t) {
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
        float x = side ? line[p] : line[18 * p];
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
        *(float4*)sm.solved[k >> 2][side][place] = {x[k], x[k + 1], x[k + 2], x[k + 3]};
        *(float4*)sm.factor[k >> 2][side][place] = {f[k], f[k + 1], f[k + 2], f[k + 3]};
    }
    __syncwarp();

    // 2. In the order of the places from here on, and in f16.
    const int c0 = 2 * l, c1 = 2 * l + 1;
    const float one_x = g == c0 ? 1.f : 0.f, one_y = g == c1 ? 1.f : 0.f;
    const u32 here = g >> 1 != l ? 0 : g & 1 ? 0xffff0000 : 0x0000ffff;
    const u32 two = here & 0x40004000, minus_one = here & 0xbc00bc00;
    const int other_g = sm.row_at[8 + g], other_0 = sm.row_at[8 + c0], other_1 = sm.row_at[8 + c1];
    auto pair = [&](float (&a)[2][2][16][4], int side, int from, float scale = 1.f) {
        return to_f16(sm.at(a, side, from + c0, g) * scale, sm.at(a, side, from + c1, g) * scale);
    };
    u32 Z = pair(sm.solved, 0, 8);
    {
        const float2 L = *(float2*)&sm.at(sm.factor, 1, 8 + g, c0), U_t = *(float2*)&sm.at(sm.factor, 0, 8 + g, c0);
        // What the pivots leave of K. Its largest entry is the unit of S, and the inverse of that the unit of N.
        const Small S0 = subtract_product({sm.K[other_g][other_0], sm.K[other_g][other_1]}, {L.x, L.y}, {U_t.x, U_t.y});
        const Small S0_t =
            subtract_product({sm.K[other_0][other_g], sm.K[other_1][other_g]}, {U_t.x, U_t.y}, {L.x, L.y});
        const float unit = fmaxf(real(__reduce_max_sync(ALL, bits(fmaxf(fabsf(S0.x), fabsf(S0.y))))), 1e-20f);
        const float to_unit = reciprocal(unit);
        u32 S = to_f16(S0.x * to_unit, S0.y * to_unit), S_t = to_f16(S0_t.x * to_unit, S0_t.y * to_unit);
        const u32 U_inverse = pair(sm.solved, 0, 0), L_inverse_t = pair(sm.solved, 1, 0, unit);
        const u32 W_t = pair(sm.solved, 1, 8);
        // (1 + Z W)^-1 by Newton's method.
        const u32 minus = multiply(Z ^ 0x80008000, W_t, minus_one);
        const u32 minus_t = multiply(W_t ^ 0x80008000, Z, minus_one);
        // It starts from 1 / (1 + trace of Z W). The trace is an integer sum in units of 2^-12, with 3072 = 1.5 * 2^11.
        const float mx = low_f16(minus), my = high_f16(minus);
        const float mine = fminf(fmaxf((-mx - 1) * one_x + (-my - 1) * one_y, 0.f), 500.f);
        const u32 sum = __reduce_add_sync(ALL, bits(mine + 3072.f)) - 32 * bits(3072.f);
        const float start = reciprocal(1 + (float)(int)sum * (1.f / 4096)), square = start * start;
        u32 Y = to_f16(2 * start * one_x + square * mx, 2 * start * one_y + square * my);
        u32 Y_t = to_f16(2 * start * one_x + square * low_f16(minus_t), 2 * start * one_y + square * high_f16(minus_t));
        UNROLL for (int k = 0; k < 3; k++) {
            const u32 E_t = multiply(Y_t, minus, two);
            const u32 Y_next = multiply(Y, E_t);
            Y_t = multiply(E_t, Y), Y = Y_next;
        }
        const u32 inverse = multiply(U_inverse, L_inverse_t);
        u32 N = multiply(inverse, Y_t), N_t = multiply(Y_t, inverse);
        UNROLL for (int k = 0; k < ROUNDS; k++) {
            const u32 change = multiply(N, multiply(S_t, Z));
            // A huge change means that the pivots were a poor choice. It has the right direction, but would leave X
            // without precision.
            const u32 low = change & 0x7fff, high = change >> 16 & 0x7fff;  // as integers, so that a NaN is the largest
            const float size = low_f16(__reduce_max_sync(ALL, low > high ? low : high));
            const float limit = size < 2 ? 1.f : 2 * reciprocal(size);
            if (size < 65504) Z = fma_f16(change, to_f16(limit, limit), Z);
            if (k + 1 < ROUNDS) {
                const u32 N_next = multiply(N, N_t), S_next = multiply(S, S_t);
                N_t = multiply(N_t, N), S_t = multiply(S_t, S), N = N_next, S = S_next;
            }
        }
    }

    // 3. X by the rows of the state, in numbers that TF32 holds exactly.
    sm.at(sm.XY, 1, sm.row_at[c0], g) = one_x, sm.at(sm.XY, 1, sm.row_at[c1], g) = one_y;
    sm.at(sm.XY, 1, other_0, g) = low_f16(Z), sm.at(sm.XY, 1, other_1, g) = high_f16(Z);
    __syncwarp();
    if (STRONGEST_FIRST) {  // or close to it: a step of the power iteration from the first pivot
        if (!side) sm.XY[0][1][me][0] = leading(f[0]);
        __syncwarp();
    }
    const int column[4] = {c0, c1, c0 + 8, c1 + 8};
    float row_x[4], row_y[4], c[4] = {0, 0, 0, 0};
    UNROLL for (int k = 0; k < 4; k++) row_x[k] = sm.at(sm.XY, 1, column[k], g);
    UNROLL for (int k = 0; k < 4; k += 2)
        mma_tf32(c, GB2.at[0][k], GB2.at[1][k], GB2.at[0][k + 1], GB2.at[1][k + 1], row_x[k], row_x[k + 1]);
    UNROLL for (int k = 0; k < 4; k += 2)
        mma_tf32(c, GB1.at[0][k], GB1.at[1][k], GB1.at[0][k + 1], GB1.at[1][k + 1], row_x[k], row_x[k + 1]);
    *(float2*)&sm.at(sm.XY, 0, g, c0) = {c[0], c[1]};
    *(float2*)&sm.at(sm.XY, 0, g + 8, c0) = {c[2], c[3]};
    __syncwarp();
    // M = X GB X^T, the overlaps of the rows `X right`.
    UNROLL for (int k = 0; k < 4; k++) row_y[k] = sm.at(sm.XY, 0, column[k], g), c[k] = 0;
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
    UNROLL for (int k = 0; k < R; k += 4) {
        const float4 x = *(const float4*)&sm.M[t & 7][k], y = *(const float4*)sm.XY[k >> 2][side][me];
        m[k] = x.x, m[k + 1] = x.y, m[k + 2] = x.z, m[k + 3] = x.w;
        v[k] = y.x, v[k + 1] = y.y, v[k + 2] = y.z, v[k + 3] = y.w;
    }
    const float least = sm.least[t & 7];
    UNROLL for (int k = 0; k < R; k++) {
        UNROLL for (int s = 0; s < k; s++) {
            const float u = __shfl_sync(ALL, m[s], k);
            m[k] -= u * m[s], v[k] -= u * v[s];
        }
        const float root = __shfl_sync(ALL, reciprocal_root(fmaxf(m[k], least)), k);
        m[k] *= root, v[k] *= root;
    }
    UNROLL for (int k = 0; k < R; k++) to[k][side][me] = v[k];
    __syncwarp();
}
