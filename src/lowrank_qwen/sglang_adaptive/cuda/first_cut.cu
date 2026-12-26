// The cut of full states after a prompt in plain CUDA: `DelayedStore.compress` (rule `rebasis`), for bfloat16 and int8.
// The layout of the pool is described in `delayed.py`.
//
// `cut_state` takes the steps of `adaptive.factor`, one state per block of four warps: start from random mixtures of
// the state's rows, multiply with the state twice and make the directions orthonormal again. It reads the state only
// once, into shared memory. There it is in f16, each line with a scale of its own: 11 bits, more than the rows can
// store. The shared memory of a core has room for four or five states then, which keeps it busy.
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

// Mirror the factors so that the first pair is the strongest direction or close to it. Their product stays the same.
// `x` has `left` too, and `spare` is overwritten.
template <int R>
FN void strongest_first(const Vectors<R>& x, Vectors<R>& spare, float (&left)[R], float (&right)[R]) {
    const int me = threadIdx.x & 15;
    float m[R], u = me == 0 ? 1.f : 0.f, w[R];
    overlaps<R>(x, *(Overlaps*)spare, m);
    UNROLL for (int step = 0; step < 6; step++) {  // of the power iteration
        float y = 0;
        UNROLL for (int s = 0; s < R; s++) y += m[s] * __shfl_sync(ALL, u, s);
        if (me >= R) y = 0;
        u = y * reciprocal(fmaxf(real(__reduce_max_sync(ALL, bits(fabsf(y)))), 1e-30f));
    }
    float square = 0;
    UNROLL for (int s = 0; s < R; s++) w[s] = __shfl_sync(ALL, u, s), square += w[s] * w[s];
    w[0] += copysignf(sqrtf(square), w[0]);
    square = 0;
    UNROLL for (int s = 0; s < R; s++) square += w[s] * w[s];
    float to_left = 0, to_right = 0;
    UNROLL for (int s = 0; s < R; s++) to_left += left[s] * w[s], to_right += right[s] * w[s];
    const float factor = 2 * reciprocal(fmaxf(square, 1e-30f));
    UNROLL for (int s = 0; s < R; s++) left[s] -= factor * to_left * w[s], right[s] -= factor * to_right * w[s];
}

// Numbers that share a scale, in int8. `largest` is the largest of them.
struct Rounding {
    float scale, inverse;
    FN explicit Rounding(float largest) {
        // 126.5 and not 127, as the scale itself is rounded.
        scale = real((bits(fmaxf(largest * (1 / 126.5f), 1e-30f)) + 0x8000) & 0xffff0000), inverse = 1 / scale;
    }
    // Up or down at random but right on average, with 16 random bits.
    FN int operator()(float x, u32 random) const { return (int)floorf(x * inverse + (float)random * (1 / 65536.f)); }
};

struct States {
    char* rows;
    const float4* dense;
    const int* slots;
    const int64_t *states, *first_rows, *strongest_rows;
    int slot_rows, heads, pool_slots, first_layer;
    u32 seed;
    // The full state of this block, and a row of the pool.
    FN const float4* full() const {
        const int64_t state = states[blockIdx.y];
        const int layer = (int)(state / ((int64_t)pool_slots * heads)) - first_layer, head = (int)(state % heads);
        return dense + (((int64_t)layer * gridDim.x + blockIdx.x) * heads + head) * DIM * CHUNKS;
    }
    FN char* row(const int64_t* table) const {
        return rows + (table[blockIdx.y] + (int64_t)slots[blockIdx.x] * slot_rows) * (INT8 ? INT8_ROW : ROW);
    }
    FN Random random() const {
        return {seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + threadIdx.x) * 0x27d4eb2f};
    }
};

template <int R>
FN void cut_state(const States& in, const float* probe) {
    __shared__ Space<R> sm;
    const int t = threadIdx.x, warp = t >> 5;

    const float4* full = in.full();
    float most = 0;
    UNROLL for (int i = 0; i < 32; i += 8) {
        float4 x[8];
        UNROLL for (int k = 0; k < 8; k++) x[k] = full[t + 128 * (i + k)];
        UNROLL for (int k = 0; k < 8; k++) {
            const int line = 4 * (i + k) + warp;
            const float largest =
                fmaxf(real(__reduce_max_sync(ALL, bits(larger(x[k].x, x[k].y, x[k].z, x[k].w)))), 1e-30f);
            most = fmaxf(most, largest);
            const float to_line = inverse_power_above(largest);
            sm.state[line][chunk_at(line, t & 31)] = halves(x[k], to_line);
            if ((t & 31) == 0) sm.scale[line] = 1 / to_line;
        }
    }
    UNROLL for (int n = 0; n < R; n++) number(sm.left, n, t) = probe[t * R + n];
    if ((t & 31) == 0) sm.largest[warp] = most;
    __syncthreads();
    const float unit = larger(sm.largest[0], sm.largest[1], sm.largest[2], sm.largest[3]), to_unit = 1 / unit;

    multiply_transposed<R>(sm, sm.left, sm.right, to_unit);
    __syncthreads();
    orthonormalize<R>(sm.right, sm.left);
    UNROLL for (int round = 0; round < 2; round++) {
        multiply<R>(sm, sm.right, sm.left, to_unit);
        __syncthreads();
        multiply_transposed<R>(sm, sm.left, sm.right, to_unit);
        __syncthreads();
        orthonormalize<R>(sm.right, sm.left);
    }
    multiply<R>(sm, sm.right, sm.left, to_unit);
    __syncthreads();

    float left[R], right[R];
    UNROLL for (int n = 0; n < R; n++) left[n] = number(sm.left, n, t), right[n] = number(sm.right, n, t);
    __syncthreads();
    if (INT8) {
        strongest_first<R>(sm.left, sm.right, left, right);
        __syncthreads();
    }

    // The rows, in place of the state. In int8 row 0 is `left` of the strongest direction in bfloat16, row R `right`.
    constexpr int BYTES = INT8 ? INT8_ROW : ROW;
    char(&rows)[17][BYTES] = *(char(*)[17][BYTES])sm.state;
    Random random = in.random();
    UNROLL for (int n = 0; n < R; n++) {
        const float a = left[n] * unit, b = right[n];
        const u32 noise = random.next();
        if (!INT8 || n == 0) {
            const u32 both = round_pair(a, b, noise);
            *(u16*)&rows[n][2 * t] = both, *(u16*)(INT8 ? &rows[R][2 * t] : &rows[n][2 * DIM + 2 * t]) = both >> 16;
            continue;
        }
        const Rounding to_left(real(__reduce_max_sync(ALL, bits(fabsf(a)))));
        const Rounding to_right(real(__reduce_max_sync(ALL, bits(fabsf(b)))));
        rows[n][t] = to_left(a, noise & 0xffff), rows[n][DIM + t] = to_right(b, noise >> 16);
        if ((t & 31) == 0) {
            *(u16*)&rows[n][2 * DIM + 2 * warp] = bits(to_left.scale) >> 16;
            *(u16*)&rows[n][2 * DIM + 8 + 2 * warp] = bits(to_right.scale) >> 16;
        }
    }
    __syncthreads();
    char *first = in.row(in.first_rows), *strongest = INT8 ? in.row(in.strongest_rows) : nullptr;
    for (int i = t; i < (R + INT8) * BYTES / 16; i += 128) {
        const int n = i / (BYTES / 16), at = i % (BYTES / 16) * 16;
        if (INT8 && at == 2 * DIM && (n == 0 || n == R)) continue;  // no scales there
        *(uint4*)((n < R ? first + n * BYTES : strongest) + at) = *(const uint4*)&rows[n][at];
    }
}

// A state that is stored in full, two lines in a row of the pool.
FN void round_state(const States& in) {
    const int t = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float4* full = in.full();
    char* first = in.row(in.first_rows);
    Random random = in.random();
    UNROLL for (int part = 0; part < 4; part++) {
        float4 x[8];
        UNROLL for (int i = 0; i < 8; i++) x[i] = full[(32 * warp + 8 * part + i) * CHUNKS + t];
        UNROLL for (int i = 0; i < 8; i++) {
            const int line = 32 * warp + 8 * part + i;
            char* row = first + (line >> 1) * (INT8 ? INT8_ROW : ROW);
            const u32 noise[2] = {random.next(), random.next()};
            if (INT8) {
                const u32 most = __reduce_max_sync(0xffu << (t & 24), bits(larger(x[i].x, x[i].y, x[i].z, x[i].w)));
                const Rounding to(real(most));
                const u32 low = bytes(to(x[i].x, noise[0] & 0xffff), to(x[i].y, noise[0] >> 16), 0x0040);
                const u32 high = bytes(to(x[i].z, noise[1] & 0xffff), to(x[i].w, noise[1] >> 16), 0x0040);
                *(u32*)(row + (line & 1) * DIM + 4 * t) = bytes(low, high, 0x5410);
                if ((t & 7) == 0) *(u16*)(row + 2 * DIM + (line & 1) * 8 + (t >> 2)) = bits(to.scale) >> 16;
            } else {
                *(uint2*)(row + (line & 1) * 2 * DIM + 8 * t) = {round_pair(x[i].x, x[i].y, noise[0]),
                                                                 round_pair(x[i].z, x[i].w, noise[1])};
            }
        }
    }
}

extern "C" __global__ void first_cut(char* rows, const float4* dense, const int* slots, const int64_t* states,
                                     const int64_t* first_rows, const int64_t* strongest_rows, int slot_rows, int heads,
                                     int pool_slots, int first_layer, u32 seed, const float* probe) {
    const States in = {rows,      dense, slots,      states,      first_rows, strongest_rows,
                       slot_rows, heads, pool_slots, first_layer, seed};
#if RANK == 0
    round_state(in);
#else
    cut_state<RANK>(in, probe);
#endif
}
