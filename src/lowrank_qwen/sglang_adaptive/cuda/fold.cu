// The periodic write-back of `DelayedStore` in plain CUDA: `delayed._fold_kernel` (rule `rebasis`) and
// `delayed._fold_dense_kernel`, for bfloat16 and int8. The layout of the pool is described there.
//
// One warp folds one low-rank state. It reads the rows twice, once for their overlaps and once to form the new
// rows, because the two products want them in different places; the second time they come from a cache.
#include "cut.h"

constexpr int DIM = 128;                      // numbers in `left` and in `right`
constexpr int ROW = 2 * DIM * 2;              // bytes of a row in bfloat16
constexpr int INT8_ROW = 2 * DIM + 16;        // in int8: the numbers, then a bfloat16 scale for every 32 of them

// The tables of `DelayedStore`, one entry per state of a size, and the slots to fold.
struct Pool {
    char* rows;
    const float* totals;
    const int* slots;
    const int64_t *states, *first_rows, *buffer_rows, *strongest_rows;
    int slot_rows, heads;
    u32 seed;
};

// How much the stored state counts, and token `n`: `delayed._weights`. Every thread asks for one n.
template <int P>
struct Weights {
    float stored, token;
    FN Weights(const float* totals, int n) {
        const float total = n >= 0 && n < P ? totals[n] : INFINITY;
        // Totals only fall from 0, and as unsigned integers the most negative number is the largest.
        const u32 lowest = __reduce_max_sync(ALL, bits(total));
        const float last = lowest >> 31 ? real(lowest) : 0.f;
        stored = expf(last), token = expf(last - total);
    }
};

// 16 bytes, or zeros where there is nothing to read.
FN void load(u32* to, const char* from, bool here = true) {
    const uint4 x = here ? *(const uint4*)from : make_uint4(0, 0, 0, 0);
    to[0] = x.x, to[1] = x.y, to[2] = x.z, to[3] = x.w;
}

FN void store(char* to, const u32* from) { *(uint4*)to = make_uint4(from[0], from[1], from[2], from[3]); }

struct LowRankSpace {
    CutSpace cut;
    float to[2][16][8];
    float weight[16];
};

template <int R, int P>
FN void fold_low_rank(const Pool& pool) {
    __shared__ LowRankSpace sm;
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int member = blockIdx.y, slot = pool.slots[blockIdx.x];
    const int64_t base = (int64_t)slot * pool.slot_rows;
    char* first = pool.rows + (pool.first_rows[member] + base) * ROW;
    char* buffer = pool.rows + (pool.buffer_rows[member] + base) * ROW;
    {
        const int n = (t + R) & 15;  // of the 16 rows: R stored ones, P tokens, and none
        const Weights<P> weights(pool.totals + (pool.states[member] + (int64_t)slot * pool.heads) * P, n - R);
        if (t < 16) sm.weight[n] = n < R ? weights.stored : n < R + P ? weights.token : 0.f;
        __syncwarp();
    }
    auto row = [&](int n) { return n < R ? first + n * ROW : buffer + (n - R) * ROW; };
    auto present = [&](int n) { return n < R || (n < R + P && sm.weight[n] > 0); };

    // The overlaps of the rows, 32 columns at a time.
    Gram G[2] = {};
    {
        u32 x[2][2][16];
        UNROLL for (int s = 0; s < 2; s++) {
            const char* from = row(g + 8 * s) + 16 * l;
            const bool here = present(g + 8 * s);
            UNROLL for (int side = 0; side < 2; side++)
                UNROLL for (int k = 0; k < 16; k += 4) load(&x[s][side][k], from + side * 2 * DIM + 16 * k, here);
        }
        UNROLL for (int side = 0; side < 2; side++)
            UNROLL for (int half = 0; half < 2; half++) {
                float c[4] = {0, 0, 0, 0};
                UNROLL for (int k = 0; k < 16; k += 2)
                    mma_bf16(c, x[0][side][k], x[1][side][k], x[0][side][k + 1], x[1][side][k + 1], x[half][side][k],
                             x[half][side][k + 1]);
                UNROLL for (int s = 0; s < 2; s++)
                    UNROLL for (int k = 0; k < 2; k++) G[side].at[s][2 * half + k] = c[2 * s + k];
            }
    }
    UNROLL for (int s = 0; s < 2; s++)
        UNROLL for (int k = 0; k < 4; k++)
            G[0].at[s][k] *= sm.weight[g + 8 * s] * sm.weight[2 * l + (k & 1) + 8 * (k >> 1)];

    cut<R, P, false>(sm.cut, G[0], G[1], sm.to, t);

    // The new rows. A thread has 16 columns of each side, of 4 old rows and then of 2 new ones.
    Random random = {pool.seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + t) * 0x27d4eb2f};
    const int old[4] = {2 * l, 2 * l + 1, 2 * l + 8, 2 * l + 9};
    u32 x[2][4][8];
    UNROLL for (int n = 0; n < 4; n++) {
        const char* from = row(old[n]) + 32 * g;
        const bool here = present(old[n]);
        UNROLL for (int side = 0; side < 2; side++)
            UNROLL for (int k = 0; k < 8; k += 4) load(&x[side][n][k], from + side * 2 * DIM + 4 * k, here);
    }
    UNROLL for (int side = 0; side < 2; side++) {
        // The weights as sums of two bfloat16 numbers.
        u32 upper[4], lower[4];
        UNROLL for (int n = 0; n < 4; n++) {
            const float to = sm.to[side][old[n]][g] * (side ? 1.f : sm.weight[old[n]]);
            upper[n] = bits(to) & 0xffff0000;
            lower[n] = bits(to - real(upper[n])) + 0x8000;
        }
        const u32 b0 = bytes(upper[0], upper[1], 0x7632), b1 = bytes(upper[2], upper[3], 0x7632);
        const u32 b2 = bytes(lower[0], lower[1], 0x7632), b3 = bytes(lower[2], lower[3], 0x7632);
        u32 made[2][8];
        UNROLL for (int k = 0; k < 8; k++) {
            const u32 a0 = bytes(x[side][0][k], x[side][1][k], 0x5410), a1 = bytes(x[side][0][k], x[side][1][k], 0x7632);
            const u32 a2 = bytes(x[side][2][k], x[side][3][k], 0x5410), a3 = bytes(x[side][2][k], x[side][3][k], 0x7632);
            float c[4] = {0, 0, 0, 0};
            mma_bf16(c, a0, a1, a2, a3, b2, b3);
            mma_bf16(c, a0, a1, a2, a3, b0, b1);
            made[0][k] = round_pair(c[0], c[2], random.next());
            made[1][k] = round_pair(c[1], c[3], random.next());
        }
        UNROLL for (int n = 0; n < 2; n++)
            if (2 * l + n < R)
                UNROLL for (int k = 0; k < 8; k += 4)
                    store(first + (2 * l + n) * ROW + side * 2 * DIM + 32 * g + 4 * k, &made[n][k]);
    }
}

// A dense state: `state * stored + sum_n token_n left_n right_n^T`. A block has 16 of its 128 lines.
template <int P>
FN void fold_dense(const Pool& pool) {
    __shared__ float weight[8];
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int member = blockIdx.y, slot = pool.slots[blockIdx.x], lines = 16 * blockIdx.z;
    const int64_t base = (int64_t)slot * pool.slot_rows;
    char* first = pool.rows + (pool.first_rows[member] + base) * ROW;
    const char* buffer = pool.rows + (pool.buffer_rows[member] + base) * ROW;
    const Weights<P> weights(pool.totals + (pool.states[member] + (int64_t)slot * pool.heads) * P, t);
    if (t < 8) weight[t] = weights.token;
    __syncwarp();
    Random random = {pool.seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + lines * 32 + t) * 0x27d4eb2f};

    // `left`, with the weights, as a sum of two bfloat16 numbers: tokens 2 l and 2 l + 1 at lines g and g + 8.
    u32 upper[2][2] = {}, lower[2][2] = {};
    u32 right[2][16] = {};
    UNROLL for (int n = 0; n < 2; n++) {
        const int token = 2 * l + n;
        if (token < P && weight[token] > 0) {
            const char* from = buffer + token * ROW;
            UNROLL for (int s = 0; s < 2; s++) {
                const float x = real((u32) * (const u16*)(from + 2 * (lines + g + 8 * s)) << 16) * weight[token];
                upper[s][n] = bits(x) & 0xffff0000;
                lower[s][n] = bits(x - real(upper[s][n])) + 0x8000;
            }
            UNROLL for (int k = 0; k < 16; k += 4) load(&right[n][k], from + 2 * DIM + 16 * k + 16 * (g >> 1));
        }
    }
    u32 a[4];
    UNROLL for (int s = 0; s < 2; s++)
        a[s] = bytes(upper[s][0], upper[s][1], 0x7632), a[2 + s] = bytes(lower[s][0], lower[s][1], 0x7632);

    // Lines g and g + 8 of the block, columns 8 l to 8 l + 7 of every 32.
    char* line[2] = {first + (lines + g) * 2 * DIM + 16 * l, first + (lines + g + 8) * 2 * DIM + 16 * l};
    u32 state[2][16];
    UNROLL for (int s = 0; s < 2; s++)
        UNROLL for (int k = 0; k < 16; k += 4) load(&state[s][k], line[s] + 16 * k);
    UNROLL for (int k = 0; k < 16; k++) {
        const u32 b = bytes(right[0][k], right[1][k], g & 1 ? 0x7632 : 0x5410);
        float c[4] = {0, 0, 0, 0};
        mma_bf16(c, a[0], a[1], a[2], a[3], b, b);
        UNROLL for (int s = 0; s < 2; s++) {
            const float x = real(state[s][k] << 16), y = real(state[s][k] & 0xffff0000);
            state[s][k] = round_pair(c[2 * s] + x * weights.stored, c[2 * s + 1] + y * weights.stored, random.next());
        }
    }
    UNROLL for (int s = 0; s < 2; s++)
        UNROLL for (int k = 0; k < 16; k += 4) store(line[s] + 16 * k, &state[s][k]);
}

// The same for int8. Products of rows are exact integer products, for each group of 32 columns with its own scales.
// The first row, the strongest direction, is in bfloat16: here it becomes two rows of int8, `upper + lower / 256`.
struct Int8Space {
    CutSpace cut;
    float to[2][16][8];
    float scale[17][8];  // of every row and group, with the weights; row 16 is `lower`
    u32 first[2][64];    // `upper` and `lower`
    float top[256];      // the new first row
};

template <int R, int P>
FN void fold_low_rank_int8(const Pool& pool) {
    __shared__ Int8Space sm;
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int member = blockIdx.y, slot = pool.slots[blockIdx.x];
    const int64_t base = (int64_t)slot * pool.slot_rows;
    char* first = pool.rows + (pool.first_rows[member] + base) * INT8_ROW;
    const char* buffer = pool.rows + (pool.buffer_rows[member] + base) * INT8_ROW;
    char* strongest = pool.rows + (pool.strongest_rows[member] + base) * INT8_ROW;
    auto row = [&](int n) { return n < R || n >= R + P ? first + (n < R ? n : 0) * INT8_ROW : buffer + (n - R) * INT8_ROW; };

    // A row that does not exist gets the scales 0, whatever is read for its numbers.
    float overlap[2];  // of the first row with itself
    {
        const int n = (t + R) & 15;
        const Weights<P> weights(pool.totals + (pool.states[member] + (int64_t)slot * pool.heads) * P, n - R);
        if (t < 16 && n > 0) {
            const float weight = n < R ? weights.stored : n < R + P ? weights.token : 0.f;
            u32 s[4];
            load(s, row(n) + 2 * DIM, n < R || weight > 0);
            UNROLL for (int side = 0; side < 2; side++) {
                const float w = side ? 1.f : weight;
                *(float4*)&sm.scale[n][4 * side] = {real(s[2 * side] << 16) * w, real(s[2 * side] & 0xffff0000) * w,
                                                    real(s[2 * side + 1] << 16) * w, real(s[2 * side + 1] & 0xffff0000) * w};
            }
        }
        // Columns 8 t to 8 t + 7 of the first row.
        u32 pairs[4], split[8];
        float x[8], square = 0;
        load(pairs, (t < 16 ? first : strongest) + 16 * (t & 15));
        UNROLL for (int k = 0; k < 8; k++) x[k] = real(k & 1 ? pairs[k / 2] & 0xffff0000 : pairs[k / 2] << 16), square += x[k] * x[k];
        float largest = fmaxf(larger(x[0], x[1], x[2], x[3]), larger(x[4], x[5], x[6], x[7]));
        largest = fmaxf(largest, __shfl_sync(ALL, largest, t ^ 1));
        largest = fmaxf(largest, __shfl_sync(ALL, largest, t ^ 2));
        const float scale = fmaxf(largest, 1e-30f) * (1 / 126.f), factor = 256 * reciprocal(scale);
        UNROLL for (int k = 0; k < 8; k++) split[k] = bits(fmaf(x[k], factor, INTEGER + 128));
        UNROLL for (int k = 0; k < 2; k++) {
            const u32 a = bytes(split[4 * k], split[4 * k + 1], 0x5140), b = bytes(split[4 * k + 2], split[4 * k + 3], 0x5140);
            sm.first[0][2 * t + k] = bytes(a, b, 0x7632), sm.first[1][2 * t + k] = bytes(a, b, 0x5410) ^ 0x80808080;
        }
        const float w = t < 16 ? weights.stored : 1.f;
        if (l == 0) sm.scale[0][g] = scale * w, sm.scale[16][g] = scale * w * (1 / 256.f);
        square *= w * w;
        UNROLL for (int k = 1; k < 16; k *= 2) square += __shfl_sync(ALL, square, t ^ k);
        overlap[0] = __shfl_sync(ALL, square, 0), overlap[1] = __shfl_sync(ALL, square, 16);
        __syncwarp();
    }

    Gram G[2] = {};
    {
        uint2 x[2][8], lower[8];
        UNROLL for (int s = 0; s < 2; s++) {
            const char* from = row(g + 8 * s) + 8 * l;
            UNROLL for (int q = 0; q < 8; q++) {
                x[s][q] = *(const uint2*)(from + 32 * q);
                if (g + 8 * s == 0) x[s][q] = *(const uint2*)&sm.first[0][8 * q + 2 * l];
            }
        }
        UNROLL for (int q = 0; q < 8; q++) lower[q] = g == 0 ? *(const uint2*)&sm.first[1][8 * q + 2 * l] : make_uint2(0, 0);
        UNROLL for (int q = 0; q < 8; q++) {
            int c[3][4];
            UNROLL for (int k = 0; k < 12; k++) c[k / 4][k % 4] = INTEGER_BITS;
            const uint2 a = x[0][q], b = x[1][q];
            mma_s8(c[0], a.x, b.x, a.y, b.y, a.x, a.y);
            mma_s8(c[1], a.x, b.x, a.y, b.y, b.x, b.y);
            mma_s8(c[2], a.x, b.x, a.y, b.y, lower[q].x, lower[q].y);
            UNROLL for (int s = 0; s < 2; s++) {
                const float scale = sm.scale[g + 8 * s][q];
                UNROLL for (int k = 0; k < 4; k++) {
                    float sum = real(c[k / 2][2 * s + k % 2]) - INTEGER;
                    if (k == 0) sum += (real(c[2][2 * s]) - INTEGER) * (1 / 256.f);  // column 0, and 0 in all others
                    G[q / 4].at[s][k] += sum * (scale * sm.scale[2 * l + k % 2 + 8 * (k / 2)][q]);
                }
            }
        }
        UNROLL for (int side = 0; side < 2; side++) {  // `lower` is in column 0 but not yet in row 0
            float mirrored[4];
            UNROLL for (int k = 0; k < 4; k++) mirrored[k] = __shfl_sync(ALL, G[side].at[k / 2][0], 4 * (2 * l + k % 2));
            if (t == 0) mirrored[0] = overlap[side];
            if (g == 0) UNROLL for (int k = 0; k < 4; k++) G[side].at[0][k] = mirrored[k];
        }
    }

    cut<R, P, true>(sm.cut, G[0], G[1], sm.to, t);

    // The new rows. A thread has columns 4 g to 4 g + 3 of every group, of 4 old rows and then of 2 new ones.
    Random random = {pool.seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + t) * 0x27d4eb2f};
    u32 old[8][5], new_scales[2][8];
    UNROLL for (int n = 0; n < 4; n++) {
        const char* from = row(4 * l + n) + 4 * g;
        UNROLL for (int q = 0; q < 8; q++) old[q][n] = *(const u32*)(from + 32 * q);
    }
    UNROLL for (int q = 0; q < 8; q++) {
        old[q][4] = l == 0 ? sm.first[1][8 * q + g] : 0;
        if (l == 0) old[q][0] = sm.first[0][8 * q + g];
    }
    UNROLL for (int q = 0; q < 8; q++) {
        // The weights of the old rows in new row g, as integers of 16 bits.
        float weight[4], sum = 0;
        UNROLL for (int n = 0; n < 4; n++) weight[n] = sm.to[q / 4][4 * l + n][g] * sm.scale[4 * l + n][q], sum += fabsf(weight[n]);
        sum += __shfl_sync(ALL, sum, t ^ 1);
        sum += __shfl_sync(ALL, sum, t ^ 2);
        sum = fmaxf(sum, 1e-30f);
        const float factor = 32640 * reciprocal(sum);  // then the results stay below 2^22
        u32 w[5];
        UNROLL for (int n = 0; n < 4; n++) w[n] = bits(fmaf(weight[n], factor, INTEGER));
        w[4] = l == 0 ? bits(fmaf(weight[0], factor * (1 / 256.f), INTEGER)) : 0;
        const u32 w01 = bytes(w[0], w[1], 0x5140), w23 = bytes(w[2], w[3], 0x5140);
        const u32 low = bytes(w01, w23, 0x5410), high = bytes(w01, w23, 0x7632);

        const u32* x = old[q];
        const u32 x01 = bytes(x[0], x[1], 0x5140), x23 = bytes(x[2], x[3], 0x5140);
        const u32 y01 = bytes(x[0], x[1], 0x7362), y23 = bytes(x[2], x[3], 0x7362);
        const u32 a[4] = {bytes(x01, x23, 0x5410), bytes(x01, x23, 0x7632), bytes(y01, y23, 0x5410), bytes(y01, y23, 0x7632)};
        float made[2][4];
        UNROLL for (int k = 0; k < 4; k += 2) {
            const u32 a2 = (x[4] >> (8 * k)) & 0xff, a3 = (x[4] >> (8 * k + 8)) & 0xff;
            int c[4] = {0, 0, 0, 0};
            mma_s8(c, a[k], a[k + 1], a2, a3, high, (w[4] >> 8) & 0xff);
            UNROLL for (int i = 0; i < 4; i++) c[i] = (c[i] << 8) + INTEGER_BITS;
            mma_s8u8(c, a[k], a[k + 1], a2, a3, low, w[4] & 0xff);
            UNROLL for (int i = 0; i < 4; i++) made[i % 2][k + i / 2] = real(c[i]) - INTEGER;
        }
        UNROLL for (int n = 0; n < 2; n++) {
            const int to = 2 * l + n;
            const float unit = __shfl_sync(ALL, sum, 4 * to) * (1 / 32640.f);
            float largest = larger(made[n][0], made[n][1], made[n][2], made[n][3]);
            UNROLL for (int k = 4; k < 32; k *= 2) largest = fmaxf(largest, __shfl_sync(ALL, largest, t ^ k));
            const float scale = scale_for(largest * unit);
            const u32 rounded = round_four(made[n], unit * reciprocal(scale), random.next());
            new_scales[n][q] = bits(scale);
            if (to > 0 && to < R) *(u32*)(first + to * INT8_ROW + 32 * q + 4 * g) = rounded;
            if (n == 0 && l == 0)
                *(float4*)&sm.top[32 * q + 4 * g] = {made[0][0] * unit, made[0][1] * unit, made[0][2] * unit, made[0][3] * unit};
        }
    }
    __syncwarp();
    if (g == 0) UNROLL for (int n = 0; n < 2; n++)
        if (2 * l + n > 0 && 2 * l + n < R) {
            u32 pairs[4];
            UNROLL for (int k = 0; k < 4; k++) pairs[k] = bytes(new_scales[n][2 * k], new_scales[n][2 * k + 1], 0x7632);
            store(first + (2 * l + n) * INT8_ROW + 2 * DIM, pairs);
        }
    u32 pairs[4];
    UNROLL for (int k = 0; k < 4; k++) pairs[k] = round_pair(sm.top[8 * t + 2 * k], sm.top[8 * t + 2 * k + 1], random.next());
    store((t < 16 ? first : strongest) + 16 * (t & 15), pairs);
}

// Two numbers in int8, bytes 0 and 2 of `x`, as bfloat16: (128 + the low 7 bits) - (128, or 256 for a negative one).
FN u32 int8_to_bf16(u32 x) {
    u32 y;
    asm("sub.bf16x2 %0, %1, %2;" : "=r"(y) : "r"((x & 0x007f007f) | 0x43004300), "r"((x & 0x00800080) | 0x43004300));
    return y;
}

template <int P>
FN void fold_dense_int8(const Pool& pool) {
    __shared__ float weight[8];
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int member = blockIdx.y, slot = pool.slots[blockIdx.x], lines = 16 * blockIdx.z;
    const int64_t base = (int64_t)slot * pool.slot_rows;
    char* first = pool.rows + (pool.first_rows[member] + base) * INT8_ROW;
    const char* buffer = pool.rows + (pool.buffer_rows[member] + base) * INT8_ROW;
    const Weights<P> weights(pool.totals + (pool.states[member] + (int64_t)slot * pool.heads) * P, t);
    if (t < 8) weight[t] = weights.token;
    __syncwarp();
    Random random = {pool.seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + lines * 32 + t) * 0x27d4eb2f};

    // Tokens 2 l and 2 l + 1: `left` at lines g and g + 8 with the weights, and `right` in the columns of this group.
    float left[2][2] = {}, right_scale[2][4] = {};
    uint2 right[2][4] = {};
    UNROLL for (int n = 0; n < 2; n++) {
        const int token = 2 * l + n;
        if (token < P && weight[token] > 0) {
            const char* from = buffer + token * INT8_ROW;
            const float scale = real((u32) * (const u16*)(from + 2 * DIM + 2 * (lines / 32)) << 16) * weight[token];
            UNROLL for (int s = 0; s < 2; s++) left[s][n] = (float)*(const signed char*)(from + lines + g + 8 * s) * scale;
            const uint2 scales = *(const uint2*)(from + 2 * DIM + 8);
            right_scale[n][0] = real(scales.x << 16), right_scale[n][1] = real(scales.x & 0xffff0000);
            right_scale[n][2] = real(scales.y << 16), right_scale[n][3] = real(scales.y & 0xffff0000);
            UNROLL for (int q = 0; q < 4; q++) right[n][q] = *(const uint2*)(from + DIM + 32 * q + 8 * (g >> 1));
        }
    }

    // Lines g and g + 8 of the block, columns 8 l to 8 l + 7 of every 32. Two lines share a row.
    char *line[2], *line_scales[2];
    uint2 state[2][4], old_scales[2];
    UNROLL for (int s = 0; s < 2; s++) {
        const int i = lines + g + 8 * s;
        char* at = first + (i >> 1) * INT8_ROW;
        line[s] = at + (i & 1) * DIM + 8 * l, line_scales[s] = at + 2 * DIM + (i & 1) * 8;
        old_scales[s] = *(const uint2*)line_scales[s];
        UNROLL for (int q = 0; q < 4; q++) state[s][q] = *(const uint2*)(line[s] + 32 * q);
    }
    u32 new_scales[2][4];
    UNROLL for (int q = 0; q < 4; q++) {
        u32 a[4];
        float scale[2], made[2][8];
        UNROLL for (int s = 0; s < 2; s++) {
            const float x = left[s][0] * right_scale[0][q], y = left[s][1] * right_scale[1][q];
            const u32 x1 = bits(x) & 0xffff0000, y1 = bits(y) & 0xffff0000;
            a[s] = bytes(x1, y1, 0x7632), a[2 + s] = bytes(bits(x - real(x1)) + 0x8000, bits(y - real(y1)) + 0x8000, 0x7632);
            const u32 pair = q < 2 ? old_scales[s].x : old_scales[s].y;
            scale[s] = real(q & 1 ? pair & 0xffff0000 : pair << 16) * weights.stored;
        }
        UNROLL for (int k = 0; k < 4; k++) {
            const u32 x = k < 2 ? right[0][q].x : right[0][q].y, y = k < 2 ? right[1][q].x : right[1][q].y;
            const u32 b = int8_to_bf16(k & 1 ? (g & 1 ? bytes(x, y, 0x0703) : bytes(x, y, 0x0602))
                                             : (g & 1 ? bytes(x, y, 0x0501) : bytes(x, y, 0x0400)));
            // Adds `scale * number` with the number in byte 1 of a float, where it reads 32768 + 128 + number.
            float c[4] = {-32896 * scale[0], -32896 * scale[0], -32896 * scale[1], -32896 * scale[1]};
            mma_bf16(c, a[0], a[1], a[2], a[3], b, b);
            UNROLL for (int s = 0; s < 2; s++) {
                const u32 four = (k < 2 ? state[s][q].x : state[s][q].y) ^ 0x80808080;
                const u32 v = k & 1 ? bytes(four, 0x47000000, 0x7424) : bytes(four, 0x47000000, 0x7404);
                const u32 w = k & 1 ? bytes(four, 0x47000000, 0x7434) : bytes(four, 0x47000000, 0x7414);
                made[s][2 * k] = fmaf(real(v), scale[s], c[2 * s]), made[s][2 * k + 1] = fmaf(real(w), scale[s], c[2 * s + 1]);
            }
        }
        UNROLL for (int s = 0; s < 2; s++) {
            const float* x = made[s];
            float largest = fmaxf(larger(x[0], x[1], x[2], x[3]), larger(x[4], x[5], x[6], x[7]));
            largest = fmaxf(largest, __shfl_sync(ALL, largest, t ^ 1));
            largest = fmaxf(largest, __shfl_sync(ALL, largest, t ^ 2));
            const float to = scale_for(largest), factor = reciprocal(to);
            new_scales[s][q] = bits(to);
            const u32 low = round_four(x, factor, random.next()), high = round_four(x + 4, factor, random.next());
            *(uint2*)(line[s] + 32 * q) = make_uint2(low, high);
        }
    }
    if (l == 0) UNROLL for (int s = 0; s < 2; s++)
        *(uint2*)line_scales[s] = make_uint2(bytes(new_scales[s][0], new_scales[s][1], 0x7632), bytes(new_scales[s][2], new_scales[s][3], 0x7632));
}

#define ARGUMENTS                                                                                                   \
    char *rows, const float *totals, const int *slots, const int64_t *states, const int64_t *first_rows,            \
        const int64_t *buffer_rows, const int64_t *strongest_rows, int slot_rows, int heads, u32 seed
#define POOL                                                                                                        \
    { rows, totals, slots, states, first_rows, buffer_rows, strongest_rows, slot_rows, heads, seed }

extern "C" __global__ void low_rank_bf16(ARGUMENTS) { fold_low_rank<RANK, PERIOD>(POOL); }
extern "C" __global__ void low_rank_int8(ARGUMENTS) { fold_low_rank_int8<RANK, PERIOD>(POOL); }
extern "C" __global__ void dense_bf16(ARGUMENTS) { fold_dense<PERIOD>(POOL); }
extern "C" __global__ void dense_int8(ARGUMENTS) { fold_dense_int8<PERIOD>(POOL); }
