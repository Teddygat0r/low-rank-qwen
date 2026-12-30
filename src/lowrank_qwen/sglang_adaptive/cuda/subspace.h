// The strongest directions of a full state, on four warps: what `first_cut.cu` and `full.h` share.
//
// The state is in shared memory in f16, each line with a scale of its own: 11 bits, more than the rows can store. Every
// round multiplies some directions with it and makes them orthonormal again.
#pragma once
#include "half.h"
#include "rows.h"

constexpr int WARPS = 4, CHUNKS = DIM / 4;  // of 4 numbers, which threads load together

template <int R>
using Vectors = float4[R > 8 ? 16 : 8][CHUNKS];
using Overlaps = float[WARPS][16][16];

template <int R>
struct Space {
    uint2 state[DIM][CHUNKS];  // see `chunk_at`
    float scale[DIM];          // of the lines, powers of two
    Vectors<R> left, right;    // the directions, one after the other
    float largest[WARPS];
};

// Where chunk `chunk` of a line of the state is. Threads that load the same chunk of 8 lines, or the same lines of 8
// chunks, find them in different banks of the shared memory.
FN int chunk_at(int line, int chunk) { return chunk ^ (line & 7) << 1; }

struct Thread {
    int t = threadIdx.x, warp = t >> 5, g = t >> 2 & 7, l = t & 3;
};

template <int N>
FN float& number(float4 (&x)[N][CHUNKS], int n, int at) { return ((float*)x[n])[at]; }

FN uint2 halves(float4 x, float scale) { return {to_f16(x.x * scale, x.y * scale), to_f16(x.z * scale, x.w * scale)}; }

// `out = state x` for R vectors, times `scale`. Every warp makes 32 rows.
template <int R>
FN void multiply(Space<R>& sm, const Vectors<R>& x, Vectors<R>& out, float scale) {
    const Thread me;
    constexpr int HALVES = R > 8 ? 2 : 1;
    float c[2][HALVES][4] = {};
    UNROLL for (int j = 0; j < CHUNKS; j += 4) {
        uint2 a[2][2], b[HALVES];
        UNROLL for (int i = 0; i < 4; i++) {
            const int line = 32 * me.warp + 8 * i + me.g;
            a[i >> 1][i & 1] = sm.state[line][chunk_at(line, me.l + j)];
        }
        UNROLL for (int h = 0; h < HALVES; h++) b[h] = halves(x[me.g + 8 * h][me.l + j], 1);
        UNROLL for (int s = 0; s < 2; s++)
            UNROLL for (int h = 0; h < HALVES; h++)
                mma_f16(c[s][h], a[s][0].x, a[s][1].x, a[s][0].y, a[s][1].y, b[h].x, b[h].y);
    }
    UNROLL for (int i = 0; i < 4; i++) {
        const int line = 32 * me.warp + 8 * i + me.g;
        const float by = sm.scale[line] * scale;
        UNROLL for (int h = 0; h < HALVES; h++)
            UNROLL for (int k = 0; k < 2; k++)
                number(out, 8 * h + 2 * me.l + k, line) = c[i >> 1][h][2 * (i & 1) + k] * by;
    }
}

// `out = state^T x`, times `scale`
template <int R>
FN void multiply_transposed(Space<R>& sm, const Vectors<R>& x, Vectors<R>& out, float scale) {
    const Thread me;
    constexpr int HALVES = R > 8 ? 2 : 1;
    float c[2][HALVES][4] = {};
    UNROLL for (int j = 0; j < CHUNKS; j += 4) {
        const int lines = 4 * (me.l + j);
        const float4 by = *(const float4*)&sm.scale[lines];
        uint2 a[4], b[HALVES];
        UNROLL for (int i = 0; i < 4; i++) a[i] = sm.state[lines + i][chunk_at(lines + i, 8 * me.warp + me.g)];
        UNROLL for (int h = 0; h < HALVES; h++) {
            const float4 y = x[me.g + 8 * h][me.l + j];
            b[h] = halves({y.x * by.x, y.y * by.y, y.z * by.z, y.w * by.w}, scale);
        }
        auto turned = [&](float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, uint2 b) {  // pairs of lines, not of columns
            mma_f16(c, bytes(a0, a1, 0x5410), bytes(a0, a1, 0x7632), bytes(a2, a3, 0x5410), bytes(a2, a3, 0x7632), b.x,
                    b.y);
        };
        UNROLL for (int h = 0; h < HALVES; h++) {
            turned(c[0][h], a[0].x, a[1].x, a[2].x, a[3].x, b[h]);
            turned(c[1][h], a[0].y, a[1].y, a[2].y, a[3].y, b[h]);
        }
    }
    UNROLL for (int s = 0; s < 2; s++)
        UNROLL for (int h = 0; h < HALVES; h++)
            UNROLL for (int k = 0; k < 4; k++)
                number(out, 8 * h + 2 * me.l + (k & 1), 32 * me.warp + 4 * me.g + 2 * s + (k >> 1)) = c[s][h][k];
}

// The overlaps of `x` with themselves, with 22 bits of both. Thread n of every warp gets row n % 16.
template <int R>
FN void overlaps(const Vectors<R>& x, Overlaps& parts, float (&row)[R]) {
    const Thread me;
    constexpr int HALVES = R > 8 ? 2 : 1;
    float c[HALVES][4] = {};
    UNROLL for (int j = 0; j < 8; j += 4) {
        float high[2][4] = {}, low[2][4] = {};
        UNROLL for (int h = 0; h < HALVES; h++) {
            const float4 a = x[me.g + 8 * h][8 * me.warp + me.l + j];
            high[h][0] = leading(a.x), high[h][1] = leading(a.y), high[h][2] = leading(a.z), high[h][3] = leading(a.w);
            low[h][0] = a.x - high[h][0], low[h][1] = a.y - high[h][1];
            low[h][2] = a.z - high[h][2], low[h][3] = a.w - high[h][3];
        }
        UNROLL for (int h = 0; h < HALVES; h++)
            UNROLL for (int k = 0; k < 4; k += 2) {
                mma_tf32(c[h], high[0][k], high[1][k], high[0][k + 1], high[1][k + 1], low[h][k], low[h][k + 1]);
                mma_tf32(c[h], low[0][k], low[1][k], low[0][k + 1], low[1][k + 1], high[h][k], high[h][k + 1]);
                mma_tf32(c[h], high[0][k], high[1][k], high[0][k + 1], high[1][k + 1], high[h][k], high[h][k + 1]);
            }
    }
    UNROLL for (int h = 0; h < HALVES; h++) {
        *(float2*)&parts[me.warp][me.g][8 * h + 2 * me.l] = {c[h][0], c[h][1]};
        *(float2*)&parts[me.warp][me.g + 8][8 * h + 2 * me.l] = {c[h][2], c[h][3]};
    }
    __syncthreads();
    UNROLL for (int k = 0; k < R; k++) row[k] = 0;
    UNROLL for (int w = 0; w < WARPS; w++)
        UNROLL for (int k = 0; k < R; k += 4) {
            const float4 part = *(const float4*)&parts[w][me.t & 15][k];
            row[k] += part.x, row[k + 1] += part.y, row[k + 2] += part.z, row[k + 3] += part.w;
        }
}

// Make `x` orthonormal, one vector after the other as Gram-Schmidt does. One that adds nothing to those before it
// becomes zero. `spare` is overwritten.
template <int R>
FN void orthonormalize(Vectors<R>& x, Vectors<R>& spare) {
    constexpr float NEGLIGIBLE = 1.1920929e-06f;  // `adaptive.negligible`: the precision of a Gram matrix
    const int t = threadIdx.x;
    UNROLL for (int pass = 0; pass < 2; pass++) {  // the second removes what rounding left behind
        float m[R], v[R];
        overlaps<R>(x, *(Overlaps*)spare, m);
        UNROLL for (int k = 0; k < R; k++) v[k] = number(x, k, t);
        UNROLL for (int k = 0; k < R; k++) {
            const float square = __shfl_sync(ALL, m[k], k);
            UNROLL for (int s = 0; s < k; s++) {
                const float u = __shfl_sync(ALL, m[s], k);
                m[k] -= u * m[s], v[k] -= u * v[s];
            }
            const float rest = __shfl_sync(ALL, m[k], k);
            const float root = rest > NEGLIGIBLE * square ? reciprocal_root(rest) : 0.f;
            m[k] *= root, v[k] *= root;
        }
        UNROLL for (int k = 0; k < R; k++) number(x, k, t) = v[k];
        __syncthreads();
    }
}
