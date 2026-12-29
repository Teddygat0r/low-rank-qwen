// Which directions of a state of rank 16 to keep, on one warp: `cut.h` for N = 16 + P <= 24 rows.
//
// The idea is that of `cut.h`: eliminate on K = GB GA with the largest diagonal entry left as pivot, then improve
// X = [1, Z] (the 1 at the pivots) by subspace iteration, then make `X right` orthonormal. What differs:
//
// * A thread has a row and a column of the state's 24. It reads the factors of a pivot from shared memory, four numbers
//   at a time that all threads want, and only the last few by shuffles.
// * The threads of the pivots go on with the elimination, which gives them the inverses of the factors for nothing: a
//   thread's own entries and what the elimination subtracts cancel, so adding the inverse of the pivot to the last of
//   them leaves the recurrence of the inverse. The same trick gives the inverse of the Cholesky factor.
// * One step of the iteration, not 7, and with a simpler inverse. What rank 16 loses is small already.
#pragma once
#include "cut.h"

struct alignas(16) Cut16Space {
    union {
        float overlaps[2][24][26];  // `left left^T` and `right right^T`. A line of 26 spreads a column over the banks.
        float K[24][26];
        float columns[4][32][4];    // [kept row / 4][column][kept row % 4]: of X GB, then of Z
        float to[2][4][24][4];      // the result, [side][kept row / 4][row of the state][kept row % 4]
    };
    union {
        struct { float U[4][24][4], L[4][24][4]; };  // [step / 4][row][step % 4]
        struct { float M[4][16][4], C[4][16][4]; };
    };
    float mix[16], first[16];
    int row_at[24];  // the pivots, then the other rows
};

struct Pair {
    float x, y;
    FN Pair leading() const { return {::leading(x), ::leading(y)}; }
    FN Pair operator-(Pair other) const { return {x - other.x, y - other.y}; }
};

// The overlaps of all rows from those of three pairs of blocks: 0 and 1 with 0, 1 and 2 with 1, 2 and 0 with 2.
// `c[pair]` is what a thread has of a product of 16 rows by 8.
FN void store_overlaps(float (&to)[24][26], const float (&c)[3][4], int g, int l) {
    UNROLL for (int pair = 0; pair < 3; pair++) {
        const int column = 8 * pair + 2 * l, other = 8 * ((pair + 1) % 3) + g;
        *(Pair*)&to[8 * pair + g][column] = {c[pair][0], c[pair][1]};
        *(Pair*)&to[other][column] = {c[pair][2], c[pair][3]};
        to[column][other] = c[pair][2], to[column + 1][other] = c[pair][3];
    }
}

FN float dot(float4 a, const float* b) { return a.x * b[0] + a.y * b[1] + a.z * b[2] + a.w * b[3]; }

template <int R, int P, bool STRONGEST_FIRST>
FN void cut16(Cut16Space& sm, int t) {
    static_assert(R == 16 && P <= 8);
    const int g = t >> 2, l = t & 3;
    const int me = t < 23 ? t : 23;  // the last threads repeat what thread 23 does
    const int c0 = 2 * l, c1 = 2 * l + 1;

    // K = GB GA with 22 bits of both, and GA relative to its largest row.
    {
        const float mine = fmaxf(sm.overlaps[0][me][me], 1e-30f);
        const float scale = reciprocal(real(__reduce_max_sync(ALL, bits(mine))));
        float upper[3][4] = {}, lower[3][4] = {};  // rows g and g + 8; row g + 16 as the sum of two
        UNROLL for (int k = 0; k < 24; k += 8) {
            Pair a1[3], a2[3], b1[3], b2[3];
            UNROLL for (int i = 0; i < 3; i++) {
                const Pair a = *(const Pair*)&sm.overlaps[1][g + 8 * i][k + c0];
                const Pair b = *(const Pair*)&sm.overlaps[0][g + 8 * i][k + c0];
                const Pair scaled = {b.x * scale, b.y * scale};
                a1[i] = a.leading(), a2[i] = a - a1[i], b1[i] = scaled.leading(), b2[i] = scaled - b1[i];
            }
            UNROLL for (int n = 0; n < 3; n++) {
                mma_tf32(upper[n], a2[0].x, a2[1].x, a2[0].y, a2[1].y, b1[n].x, b1[n].y);
                mma_tf32(upper[n], a1[0].x, a1[1].x, a1[0].y, a1[1].y, b2[n].x, b2[n].y);
                mma_tf32(upper[n], a1[0].x, a1[1].x, a1[0].y, a1[1].y, b1[n].x, b1[n].y);
                mma_tf32(lower[n], a1[2].x, 0, a1[2].y, 0, b2[n].x, b2[n].y);
                mma_tf32(lower[n], a1[2].x, a2[2].x, a1[2].y, a2[2].y, b1[n].x, b1[n].y);
            }
        }
        __syncwarp();
        UNROLL for (int n = 0; n < 3; n++) {
            *(Pair*)&sm.K[g][8 * n + c0] = {upper[n][0], upper[n][1]};
            *(Pair*)&sm.K[g + 8][8 * n + c0] = {upper[n][2], upper[n][3]};
            *(Pair*)&sm.K[g + 16][8 * n + c0] = {lower[n][0] + lower[n][2], lower[n][1] + lower[n][3]};
        }
        __syncwarp();
    }

    // K = L U on the pivots, U with ones on its diagonal.
    int step = me < R + P ? -1 : R;
    {
        float u[16], w[16];  // this thread's column of U and row of L; for a pivot, its column of L^-1 and row of U^-1
        float diagonal = sm.K[me][me], least, own_inverse = 0;
        UNROLL for (int k = 0; k < R; k++) {
            const u32 key = step < 0 ? (bits(fmaxf(diagonal, 0.f)) & ~63u) | 32 | me : 0;
            const int p = __reduce_max_sync(ALL, key) & 31;
            float x = sm.K[p][me], y = sm.K[me][p];
            UNROLL for (int s = 0; s < k / 4; s++) {
                x -= dot(*(const float4*)sm.L[s][p], u + 4 * s);
                y -= dot(*(const float4*)sm.U[s][p], w + 4 * s);
            }
            UNROLL for (int s = k & ~3; s < k; s++) {
                x -= __shfl_sync(ALL, w[s], p) * u[s];
                y -= __shfl_sync(ALL, u[s], p) * w[s];
            }
            const float size = __shfl_sync(ALL, x, p);
            if (k == 0) least = NEGLIGIBLE * fmaxf(size, 1.f);
            const float inverse = size > least ? reciprocal(size) : 0.f;
            u[k] = x * inverse, w[k] = y;
            diagonal -= u[k] * y;
            if (me == p) step = k, own_inverse = inverse, u[k] += inverse, w[k] += 1;
            if (k % 4 == 3) {
                *(float4*)sm.U[k >> 2][me] = {u[k - 3], u[k - 2], u[k - 1], u[k]};
                *(float4*)sm.L[k >> 2][me] = {w[k - 3], w[k - 2], w[k - 1], w[k]};
                __syncwarp();
            }
        }
        // By place from here on.
        const u32 others = __reduce_or_sync(ALL, step < 0 || step == R ? 1u << me : 0u);
        const int place = step < 0 || step == R ? 16 + __popc(others & ((1u << me) - 1)) : step;
        sm.row_at[place] = me;
        UNROLL for (int s = 0; s < 4; s++) {
            *(float4*)sm.U[s][place] = {u[4 * s], u[4 * s + 1], u[4 * s + 2], u[4 * s + 3]};
            *(float4*)sm.L[s][place] = {w[4 * s], w[4 * s + 1], w[4 * s + 2], w[4 * s + 3]};
        }
        if (place < 16) {
            sm.U[place >> 2][place][place & 3] = own_inverse, sm.L[place >> 2][place][place & 3] = 1;
            if (STRONGEST_FIRST) sm.mix[place] = place ? u[0] : 1.f;
        }
        __syncwarp();
    }

    // Z, and a step of the iteration Z <- Z + K_pivots^-1 Z S, with S what the pivots leave of K. In f16.
    u32 Z[2];  // rows g and g + 8
    {
        auto pair = [&](const float (&from)[4][24][4], int place, int k, float scale = 1.f) {
            const Pair x = *(const Pair*)&from[k >> 2][place][k & 3];
            return to_f16(x.x * scale, x.y * scale);
        };
        // Below the diagonal is what is left of the factors.
        const u32 upper = (c0 >= g ? 0x0000ffff : 0) | (c1 >= g ? 0xffff0000 : 0);
        const u32 U_inverse[4] = {pair(sm.L, g, c0) & upper, 0, pair(sm.L, g, 8 + c0), pair(sm.L, g + 8, 8 + c0) & upper};
        u32 Z0[2] = {0, 0};
        mma_f16(Z0[0], Z0[1], U_inverse[0], U_inverse[1], U_inverse[2], U_inverse[3], pair(sm.U, 16 + g, c0),
                pair(sm.U, 16 + g, 8 + c0));
        const int other = sm.row_at[16 + g];
        float s[4] = {sm.K[sm.row_at[16 + c0]][other], sm.K[sm.row_at[16 + c1]][other], 0, 0};
        UNROLL for (int k = 0; k < 16; k += 8) {
            const Pair a = *(const Pair*)&sm.U[(k + c0) >> 2][16 + g][c0 & 3], a1 = a.leading(), a2 = a - a1;
            const Pair b = *(const Pair*)&sm.L[(k + c0) >> 2][16 + g][c0 & 3], b1 = b.leading(), b2 = b - b1;
            mma_tf32(s, -a1.x, 0, -a1.y, 0, b2.x, b2.y);
            mma_tf32(s, -a1.x, -a2.x, -a1.y, -a2.y, b1.x, b1.y);
        }
        s[0] += s[2], s[1] += s[3];
        const float unit = fmaxf(real(__reduce_max_sync(ALL, bits(fmaxf(fabsf(s[0]), fabsf(s[1]))))), 1e-20f);
        const float to_unit = reciprocal(unit);
        const u32 S_t = to_f16(s[0] * to_unit, s[1] * to_unit);
        // K_pivots^-1 = U^-1 L^-1
        u32 N[4] = {0, 0, 0, 0};
        mma_f16(N[0], N[1], U_inverse[0], U_inverse[1], U_inverse[2], U_inverse[3], pair(sm.U, g, c0, unit) & upper,
                pair(sm.U, g, 8 + c0, unit));
        mma_f16(N[2], N[3], U_inverse[0], U_inverse[1], U_inverse[2], U_inverse[3], 0,
                pair(sm.U, g + 8, 8 + c0, unit) & upper);
        u32 ZS_t[2] = {0, 0}, unused[2] = {0, 0}, change[2] = {0, 0};
        UNROLL for (int h = 0; h < 2; h++) mma_f16(ZS_t[h], unused[h], S_t, 0, Z0[h]);
        mma_f16(change[0], change[1], N[0], N[1], N[2], N[3], ZS_t[0], ZS_t[1]);
        // A huge change means that the pivots were a poor choice. It has the right direction, but would leave X without
        // precision.
        u32 most = 0;  // as integers, so that a NaN is the largest
        UNROLL for (int h = 0; h < 2; h++) {
            const u32 low = change[h] & 0x7fff, high = change[h] >> 16 & 0x7fff, larger = low > high ? low : high;
            most = most > larger ? most : larger;
        }
        const float size = low_f16(__reduce_max_sync(ALL, most));
        const float limit = size < 2 ? 1.f : size < 65504 ? 2 * reciprocal(size) : 0.f;
        const u32 limits = to_f16(limit, limit);
        UNROLL for (int h = 0; h < 2; h++) Z[h] = size < 65504 ? fma_f16(change[h], limits, Z0[h]) : Z0[h];
    }

    // Y = X GB and M = X GB X^T, the overlaps of the rows `X right`. All by place. TF32 holds Z exactly.
    const Pair z[2] = {{low_f16(Z[0]), high_f16(Z[0])}, {low_f16(Z[1]), high_f16(Z[1])}};
    {
        const auto& GB = sm.overlaps[1];
        const int kept[2] = {sm.row_at[g], sm.row_at[g + 8]};
        const int other[2] = {sm.row_at[16 + c0], sm.row_at[16 + c1]};
        float y[3][4], m[2][4];
        UNROLL for (int n = 0; n < 3; n++) {
            const int x_row = sm.row_at[8 * n + c0], y_row = sm.row_at[8 * n + c1], column = sm.row_at[8 * n + g];
            y[n][0] = GB[kept[0]][x_row], y[n][1] = GB[kept[0]][y_row];
            y[n][2] = GB[kept[1]][x_row], y[n][3] = GB[kept[1]][y_row];
            const Pair b = {GB[other[0]][column], GB[other[1]][column]}, b1 = b.leading(), b2 = b - b1;
            mma_tf32(y[n], z[0].x, z[1].x, z[0].y, z[1].y, b2.x, b2.y);
            mma_tf32(y[n], z[0].x, z[1].x, z[0].y, z[1].y, b1.x, b1.y);
        }
        const Pair a[2] = {{y[2][0], y[2][1]}, {y[2][2], y[2][3]}};
        const Pair a1[2] = {a[0].leading(), a[1].leading()}, a2[2] = {a[0] - a1[0], a[1] - a1[1]};
        UNROLL for (int n = 0; n < 2; n++) {
            UNROLL for (int k = 0; k < 4; k++) m[n][k] = y[n][k];
            mma_tf32(m[n], a2[0].x, a2[1].x, a2[0].y, a2[1].y, z[n].x, z[n].y);
            mma_tf32(m[n], a1[0].x, a1[1].x, a1[0].y, a1[1].y, z[n].x, z[n].y);
        }
        __syncwarp();
        UNROLL for (int h = 0; h < 2; h++) {
            const int row = g + 8 * h;
            auto put = [&](int column, float x, float y) {
                sm.columns[row >> 2][column][row & 3] = x, sm.columns[row >> 2][column + 1][row & 3] = y;
            };
            UNROLL for (int n = 0; n < 3; n++) put(8 * n + c0, y[n][2 * h], y[n][2 * h + 1]);
            put(24 + c0, z[h].x, z[h].y);
            UNROLL for (int n = 0; n < 2; n++)
                *(Pair*)&sm.M[2 * n + (l >> 1)][row][c0 & 3] = {m[n][2 * h], m[n][2 * h + 1]};
        }
        __syncwarp();
    }

    // Forward substitution on the columns of M (`m`), and on those of Y and of Z (`v`).
    const int column = t & 15;
    float m[16], v[16];
    UNROLL for (int k = 0; k < 16; k += 4) {
        const float4 x = *(const float4*)sm.M[k >> 2][column], y = *(const float4*)sm.columns[k >> 2][t];
        m[k] = x.x, m[k + 1] = x.y, m[k + 2] = x.z, m[k + 3] = x.w;
        v[k] = y.x, v[k + 1] = y.y, v[k + 2] = y.z, v[k + 3] = y.w;
    }
    float mixed = 1;  // how large the coefficients of the first row are
    if (STRONGEST_FIRST) {
        // The first row of X becomes the row of K at the first pivot, or close to it: a step of the power iteration.
        float mixed_m = 0, mixed_v = 0;
        UNROLL for (int k = 0; k < 16; k += 4) {
            const float4 by = *(const float4*)&sm.mix[k];
            mixed_m += dot(by, m + k), mixed_v += dot(by, v + k);
        }
        mixed = real(__reduce_max_sync(ALL, bits(fabsf(sm.mix[column]))));  // at least 1, that of the first pivot
        m[0] = mixed_m, v[0] = mixed_v;
        if (t < 16) sm.first[t] = mixed_m;
        __syncwarp();
        if (column == 0) {
            float corner = 0;
            UNROLL for (int k = 0; k < 16; k += 4) {
                const float4 x = *(const float4*)&sm.first[k], by = *(const float4*)&sm.mix[k];
                m[k] = x.x, m[k + 1] = x.y, m[k + 2] = x.z, m[k + 3] = x.w;
                corner += dot(by, m + k);
            }
            m[0] = corner;
        }
    }
    float own_root = 0;
    UNROLL for (int k = 0; k < 16; k++) {
        UNROLL for (int s = 0; s < k / 4; s++) {
            const float4 c = *(const float4*)sm.C[s][k];
            m[k] -= dot(c, m + 4 * s), v[k] -= dot(c, v + 4 * s);
        }
        UNROLL for (int s = k & ~3; s < k; s++) {
            const float c = __shfl_sync(ALL, m[s], k);
            m[k] -= c * m[s], v[k] -= c * v[s];
        }
        // What is left of a row may be nothing but rounding errors, for example where keys repeat. They grow with the
        // square of its coefficients, which are here before the scaling: those of the rows of X, and those in Z.
        const float coefficient = t >= 24 ? v[k] : t < 16 && column < k ? (column ? m[k] : m[k] * mixed) : k ? 1 : mixed;
        const float most = real(__reduce_max_sync(ALL, bits(fabsf(coefficient))));
        const float left = fmaxf(m[k], 4 * NEGLIGIBLE * most * most + 1e-30f);
        const float root = __shfl_sync(ALL, reciprocal_root(left), k);
        m[k] *= root, v[k] *= root;
        if (column == k) own_root = root, m[k] += root;  // from here on the column of the inverse
        if (k % 4 == 3 && k < 15) {
            if (t < 16) *(float4*)sm.C[k >> 2][column] = {m[k - 3], m[k - 2], m[k - 1], m[k]};
            __syncwarp();
        }
    }

    // `to_left = C Y` and `to_right = C X`, with C the inverse of the factor: its columns at the pivots, `C Z` elsewhere.
    UNROLL for (int k = 0; k < 16; k++) m[k] = column < k ? m[k] : column == k ? own_root : 0.f;
    if (STRONGEST_FIRST) {
        if (t == 0) UNROLL for (int k = 0; k < 16; k += 4) *(float4*)&sm.first[k] = {m[k], m[k + 1], m[k + 2], m[k + 3]};
        const float by = column ? sm.mix[column] : 0.f;
        __syncwarp();
        UNROLL for (int k = 0; k < 16; k += 4) {
            const float4 x = *(const float4*)&sm.first[k];
            m[k] += by * x.x, m[k + 1] += by * x.y, m[k + 2] += by * x.z, m[k + 3] += by * x.w;
        }
    }
    __syncwarp();
    const int row = sm.row_at[t < 24 ? t : t - 8];
    UNROLL for (int k = 0; k < 16; k += 4) {
        *(float4*)sm.to[t < 24 ? 0 : 1][k >> 2][row] = {v[k], v[k + 1], v[k + 2], v[k + 3]};
        if (t < 16) *(float4*)sm.to[1][k >> 2][row] = {m[k], m[k + 1], m[k + 2], m[k + 3]};
    }
    __syncwarp();
}
