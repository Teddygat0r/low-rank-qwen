// The write-back of KDA states in int8 (`sglang_kda.store`): `fold.cu` and `fold16.cu` for rows of two kinds. The stored
// rows are in int8, but the first, the strongest direction, is in bfloat16. A token is `write` in int8 and `key / D` in
// bfloat16 (`MIXED` in `state.h`).
//
// Every row becomes numbers in bfloat16 as soon as it is read, `right` already multiplied by `D`. From there on it is the
// write-back in bfloat16. f16, which that of Gated DeltaNet in int8 uses, has more digits but not the range: `D` makes some
// rows and channels smaller than others by many powers of ten. The new numbers go from float32 to int8 directly.
//
// Compiled with -DKDA=1 and -DRANK=4, 8 or 16, or 0 for full-size states. The buffer has 8 rows.
#include "cut16.h"
#include "rows.h"

static_assert(KDA && PERIOD == 8);
constexpr int R = RANK;
[[maybe_unused]] constexpr int P = PERIOD;
constexpr int TOKEN_ROW = 400, TOKEN_RIGHT = DIM + 16;  // bytes: `write`, its 4 scales, 8 unused ones, `key / D`

// Where a state is.
struct Rows {
    char *first, *strongest;
    const char* buffer;
    FN Rows(const Pool& pool, int member, int slot) {
        char* rows = pool.rows + (int64_t)slot * pool.slot_rows * INT8_ROW;
        first = rows + pool.first_rows[member] * INT8_ROW, buffer = rows + pool.buffer_rows[member] * INT8_ROW;
        strongest = rows + pool.strongest_rows[member] * INT8_ROW;
    }
    FN char* stored(int n) const { return first + (n < R ? n : 0) * INT8_ROW; }
    FN const char* token(int n) const { return buffer + n * TOKEN_ROW; }
};

// ---- from int8 and back ----

// Turns bytes into floats, `scale` times what is in them. With the byte `x ^ 0x80` as its second lowest one, a float
// from 2^15 on is 2^15 + 128 + x. So this takes one instruction for the byte and one for the rest, and is exact.
struct Step {
    float scale, offset;
    FN explicit Step(float scale) : scale(scale), offset(scale * -32896.f) {}
    template <int I> FN float number(u32 flipped) const {
        return fmaf(real(bytes(flipped, 0x47000000, 0x7404 + 16 * I)), scale, offset);
    }
};
constexpr u32 FLIP = 0x80808080;

// Halves go to the even number. An int8 number times a scale has at most 15 bits, so there are many of them, and always
// up would let the states grow by 1e-4 per write-back.
FN u32 nearest_pair(float low, float high) {
    u32 pair;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(high), "f"(low));
    return pair;
}

// Four numbers as two pairs in bfloat16, times those of `D` if there are any.
FN void widen(u32* to, u32 x, const Step& step) {
    x ^= FLIP;
    to[0] = nearest_pair(step.number<0>(x), step.number<1>(x));
    to[1] = nearest_pair(step.number<2>(x), step.number<3>(x));
}
FN void widen(u32* to, u32 x, const Step& step, const float* decay) {
    x ^= FLIP;
    to[0] = nearest_pair(step.number<0>(x) * decay[0], step.number<1>(x) * decay[1]);
    to[1] = nearest_pair(step.number<2>(x) * decay[2], step.number<3>(x) * decay[3]);
}

// The scale for numbers of which `largest` is the largest: that of `delayed._store_int8`.
FN float scale_of(float largest) { return real((bits(fmaxf(largest * (1 / 126.5f), 1e-30f)) + 0x8000) & 0xffff0000); }

// Four numbers in int8, each rounded up or down at random but right on average. From 2^15 on a float has 8 bits behind
// the point, which start with the random ones; what they carry over is in the byte above them.
FN u32 narrow(const float* x, float per_step, u32 random) {
    u32 y[4];
    UNROLL for (int i = 0; i < 4; i++) y[i] = bits(fmaf(x[i], per_step, real(bytes(random, 0x47400000, 0x7650 + i))));
    return bytes(bytes(y[0], y[1], 0x0051), bytes(y[2], y[3], 0x0051), 0x5410);
}

FN void load_floats(float* to, const float* from) {
    const float4 x = *(const float4*)from;
    to[0] = x.x, to[1] = x.y, to[2] = x.z, to[3] = x.w;
}

FN float largest_of(const float* x) {  // of 16
    return fmaxf(fmaxf(larger(x[0], x[1], x[2], x[3]), larger(x[4], x[5], x[6], x[7])),
                 fmaxf(larger(x[8], x[9], x[10], x[11]), larger(x[12], x[13], x[14], x[15])));
}

#if RANK
// ---- low-rank states ----

// The rows form blocks of 8: the tokens, then the stored rows. For rank 4 the last 4 rows of a block do not exist.
constexpr int BLOCKS = R == 16 ? 3 : 2;

struct alignas(16) Space {
#if RANK == 16
    Cut16Space cut;
    FN float to(int side, int kept, int old) const { return cut.to[side][kept >> 2][old][kept & 3]; }
#else
    CutSpace cut;
    Coefficients coefficients;
    FN float to(int side, int kept, int old) const { return coefficients[kept][side][old]; }
#endif
    alignas(16) float decay[DIM];  // `D`
    u32 top[2][DIM / 2];           // the first stored row in bfloat16, `right` already times `D`
    float scale[2][4][24];         // [side][group of 32 columns][row]; 0 for the first stored row, and for no row
    float length[24], inverse[24];  // see `LowRankSpace` in `fold.cu`
    alignas(16) u16 new_scales[R][2][4];
};

FN void fold(const Pool& pool) {
    __shared__ Space sm;
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int member = blockIdx.y, slot = pool.slots[blockIdx.x];
    const Rows rows(pool, member, slot);
    const Channels channels(pool, member, slot);
    Random random = {pool.seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + t) * 0x27d4eb2f};

    // All reads first, so that they wait for memory together. For the overlaps, a thread has 16 columns of every 64.
    u32 left[BLOCKS][2][4], right[BLOCKS - 1][2][4], keys[2][8];
    UNROLL for (int h = 0; h < 2; h++) {
        load(left[0][h], rows.token(g) + 16 * l + 64 * h);
        UNROLL for (int k = 0; k < 8; k += 4) load(&keys[h][k], rows.token(g) + TOKEN_RIGHT + 32 * l + 128 * h + 4 * k);
        UNROLL for (int s = 1; s < BLOCKS; s++) {
            const char* from = rows.stored(g + 8 * (s - 1)) + 16 * l + 64 * h;
            load(left[s][h], from), load(right[s - 1][h], from + DIM);
        }
    }
    const float4 some_decay = *(const float4*)(channels.decay + 4 * t);
    const uint2 top_left = *(const uint2*)(rows.first + 8 * t), top_right = *(const uint2*)(rows.strongest + 8 * t);
    const uint4 pairs = *(const uint4*)(t < P ? rows.token(t) + DIM : rows.stored(t - P) + 2 * DIM);

    const bool all_here = (channels.tokens & 0xff) == 0xff;  // buffers are hardly ever not full
    auto clear = [&](u32* numbers, int count, int n) {       // of token `n`, if it does not exist
        const u32 mask = channels.tokens >> n & 1 ? ~0u : 0u;
        UNROLL for (int k = 0; k < count; k++) keep(numbers[k], mask);
    };
    *(float4*)&sm.decay[4 * t] = some_decay;
    *(uint2*)&sm.top[0][2 * t] = top_left;
    // Rounded at random: this row is in bfloat16 for good, and the nearest would undo a decay close to 1 every time.
    *(uint2*)&sm.top[1][2 * t] = make_uint2(
        round_pair(real(top_right.x << 16) * some_decay.x, real(top_right.x & 0xffff0000) * some_decay.y, random.next()),
        round_pair(real(top_right.y << 16) * some_decay.z, real(top_right.y & 0xffff0000) * some_decay.w, random.next()));
    if (t < 24) {
        const bool in_int8 = t < P ? channels.tokens >> t & 1 : t > P && t < P + R;
        const u32 x[4] = {pairs.x, pairs.y, pairs.z, pairs.w};
        UNROLL for (int q = 0; q < 8; q++)
            sm.scale[q >> 2][q & 3][t] = in_int8 ? real(q & 1 ? x[q >> 1] & 0xffff0000 : x[q >> 1] << 16) : 0.f;
    }
    __syncwarp();

    // The overlaps of the rows, those of `right` first: their lengths are the weights of `left`.
#if RANK != 16
    Gram G[2];
#endif
    UNROLL for (int turn = 0; turn < 2; turn++) {
        const int side = 1 - turn;
        u32 x[BLOCKS][16];
        UNROLL for (int h = 0; h < 2; h++) {
            const int group = 2 * h + (l >> 1), column = 16 * l + 64 * h;
            float decay[16];
            if (side) UNROLL for (int k = 0; k < 16; k += 4) load_floats(&decay[k], &sm.decay[column + k]);
            if (side) {
                if (!all_here) clear(keys[h], 8, g);
                UNROLL for (int k = 0; k < 8; k++) x[0][8 * h + k] = decayed(keys[h][k], &decay[2 * k]);
            } else {
                const Step step(sm.scale[0][group][g]);
                UNROLL for (int k = 0; k < 4; k++) widen(&x[0][8 * h + 2 * k], left[0][h][k], step);
            }
            UNROLL for (int s = 1; s < BLOCKS; s++) {
                const Step step(sm.scale[side][group][g + 8 * s]);
                UNROLL for (int k = 0; k < 4; k++) {
                    u32* to = &x[s][8 * h + 2 * k];
                    if (side) widen(to, right[s - 1][h][k], step, &decay[4 * k]);
                    else widen(to, left[s][h][k], step);
                }
            }
            if (g == 0) UNROLL for (int k = 0; k < 8; k += 4)
                load(&x[1][8 * h + k], (const char*)&sm.top[side][column / 2 + k]);
        }
#if RANK == 16
        float c[3][4] = {};
        UNROLL for (int pair = 0; pair < 3; pair++) {
            const u32 *a = x[pair], *b = x[(pair + 1) % 3];
            UNROLL for (int k = 0; k < 16; k += 2) mma_bf16(c[pair], a[k], b[k], a[k + 1], b[k + 1], a[k], a[k + 1]);
        }
        if (side) {
            if (l == g >> 1)  // this thread has the diagonal
                UNROLL for (int s = 0; s < 3; s++)
                    unit_length(c[s][g & 1], true, sm.length[8 * s + g], sm.inverse[8 * s + g]);
            __syncwarp();
        }
        const float* weight = side ? sm.inverse : sm.length;
        UNROLL for (int pair = 0; pair < 3; pair++) {
            const float w0 = weight[8 * pair + g], w1 = weight[8 * ((pair + 1) % 3) + g];
            const Pair w = *(const Pair*)&weight[8 * pair + 2 * l];
            c[pair][0] *= w0 * w.x, c[pair][1] *= w0 * w.y, c[pair][2] *= w1 * w.x, c[pair][3] *= w1 * w.y;
        }
        store_overlaps(sm.cut.overlaps[side], c, g, l);
#else
        UNROLL for (int half = 0; half < 2; half++) {
            float c[4] = {0, 0, 0, 0};
            UNROLL for (int k = 0; k < 16; k += 2)
                mma_bf16(c, x[0][k], x[1][k], x[0][k + 1], x[1][k + 1], x[half][k], x[half][k + 1]);
            UNROLL for (int k = 0; k < 4; k++) G[side].at[k >> 1][2 * half + (k & 1)] = c[k];
        }
        if (side) {
            if (l == g >> 1)
                UNROLL for (int s = 0; s < 2; s++)
                    unit_length(G[1].at[s][2 * s + (g & 1)], g + 8 * s < P + R, sm.length[g + 8 * s], sm.inverse[g + 8 * s]);
            __syncwarp();
        }
        const float* weight = side ? sm.inverse : sm.length;
        UNROLL for (int s = 0; s < 2; s++)
            UNROLL for (int k = 0; k < 4; k++)
                G[side].at[s][k] *= weight[g + 8 * s] * weight[2 * l + (k & 1) + 8 * (k >> 1)];
#endif
    }
#if RANK == 16
    __syncwarp();
    cut16<R, P, true>(sm.cut, t);
#else
    cut<R, P, true>(sm.cut, G[0], G[1], sm.coefficients, t);
#endif

    // The new rows 2 l and 2 l + 1, and for rank 16 also 2 l + 8 and 2 l + 9. A thread has columns 16 g to 16 g + 15 of each
    // side, which share a scale with those of the next or the last group.
    UNROLL for (int n = 0; n < 2; n++) {
        load(left[0][n], rows.token(2 * l + n) + 16 * g);
        UNROLL for (int k = 0; k < 8; k += 4) load(&keys[n][k], rows.token(2 * l + n) + TOKEN_RIGHT + 32 * g + 4 * k);
        UNROLL for (int s = 1; s < BLOCKS; s++) {
            const char* from = rows.stored(8 * (s - 1) + 2 * l + n) + 16 * g;
            load(left[s][n], from), load(right[s - 1][n], from + DIM);
        }
        if (!all_here) clear(keys[n], 8, 2 * l + n);
    }
    constexpr int NEW = R == 16 ? 2 : 1;
    UNROLL for (int side = 0; side < 2; side++) {
        u32 y[BLOCKS][2][8], upper[NEW][BLOCKS], lower[NEW][BLOCKS];  // the weights as sums of two bfloat16 numbers
        float decay[16];
        if (side) UNROLL for (int k = 0; k < 16; k += 4) load_floats(&decay[k], &sm.decay[16 * g + k]);
        UNROLL for (int s = 0; s < BLOCKS; s++) {
            u32 high[NEW][2], low[NEW][2];
            UNROLL for (int n = 0; n < 2; n++) {
                const int old = 8 * s + 2 * l + n;
                if (side && s == 0) {
                    UNROLL for (int k = 0; k < 8; k++) y[0][n][k] = decayed(keys[n][k], &decay[2 * k]);
                } else {
                    const Step step(sm.scale[side][g >> 1][old]);
                    UNROLL for (int k = 0; k < 4; k++)
                        if (side) widen(&y[s][n][2 * k], right[s - 1][n][k], step, &decay[4 * k]);
                        else widen(&y[s][n][2 * k], left[s][n][k], step);
                }
                const float weight = side ? sm.inverse[old] : sm.length[old];
                UNROLL for (int h = 0; h < NEW; h++) {
                    const float to = sm.to(side, 8 * h + g, old) * weight;
                    high[h][n] = bits(to) & 0xffff0000, low[h][n] = bits(to - real(high[h][n])) + 0x8000;
                }
            }
            UNROLL for (int h = 0; h < NEW; h++)
                upper[h][s] = bytes(high[h][0], high[h][1], 0x7632), lower[h][s] = bytes(low[h][0], low[h][1], 0x7632);
        }
        if (l == 0) UNROLL for (int k = 0; k < 8; k += 4) load(&y[1][0][k], (const char*)&sm.top[side][8 * g + k]);

        float made[NEW][2][16];
        UNROLL for (int k = 0; k < 8; k++) {
            u32 a[BLOCKS][2];
            UNROLL for (int s = 0; s < BLOCKS; s++)
                a[s][0] = bytes(y[s][0][k], y[s][1][k], 0x5410), a[s][1] = bytes(y[s][0][k], y[s][1][k], 0x7632);
            UNROLL for (int h = 0; h < NEW; h++) {
                float c[4] = {0, 0, 0, 0};
                if constexpr (BLOCKS == 3)  // both parts at once
                    mma_bf16(c, a[2][0], a[2][1], a[2][0], a[2][1], lower[h][2], upper[h][2]);
                mma_bf16(c, a[0][0], a[0][1], a[1][0], a[1][1], lower[h][0], lower[h][1]);
                mma_bf16(c, a[0][0], a[0][1], a[1][0], a[1][1], upper[h][0], upper[h][1]);
                made[h][0][2 * k] = c[0], made[h][0][2 * k + 1] = c[2];
                made[h][1][2 * k] = c[1], made[h][1][2 * k + 1] = c[3];
            }
        }
        UNROLL for (int h = 0; h < NEW; h++)
            UNROLL for (int n = 0; n < 2; n++) {
                const float* x = made[h][n];
                const int to = 8 * h + 2 * l + n;
                float most = largest_of(x);
                most = fmaxf(most, __shfl_sync(ALL, most, t ^ 4));
                if (to >= R) continue;
                if (to == 0) {  // the strongest direction, or close to it
                    u32 pairs[8];
                    UNROLL for (int k = 0; k < 8; k++) pairs[k] = round_pair(x[2 * k], x[2 * k + 1], random.next());
                    UNROLL for (int k = 0; k < 8; k += 4) store((side ? rows.strongest : rows.first) + 32 * g + 4 * k, &pairs[k]);
                    continue;
                }
                const float scale = scale_of(most), per_step = reciprocal(scale);
                if (!(g & 1)) sm.new_scales[to][side][g >> 1] = bits(scale) >> 16;
                u32 numbers[4];
                UNROLL for (int k = 0; k < 4; k++) numbers[k] = narrow(&x[4 * k], per_step, random.next());
                store(rows.first + to * INT8_ROW + side * DIM + 16 * g, numbers);
            }
    }
    __syncwarp();
    if (t > 0 && t < R) {
        u32 scales[4];
        load(scales, (const char*)sm.new_scales[t]), store(rows.first + t * INT8_ROW + 2 * DIM, scales);
    }
}

// Fewer registers let more warps run at a time; these limits were the fastest of 72, 80, ..., 128, 144, 160 and 192.
#ifndef LIMIT
#define LIMIT (RANK == 16 ? 128 : 96)
#endif
extern "C" __global__ __maxnreg__(LIMIT) void low_rank(ARGUMENTS) { fold(POOL); }

#else
// ---- full-size states ----

// `(stored + sum_n left_n right_n^T) D`. A block has 16 of the 128 lines, of which two share a row of the pool.
FN void fold(const Pool& pool) {
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int lines = 16 * blockIdx.x, slot = pool.slots[blockIdx.y], member = blockIdx.z;
    const Rows rows(pool, member, slot);
    const Channels channels(pool, member, slot);

    // All reads first, so that they wait for memory together. Lines g and g + 8 of the block, columns 16 l to 16 l + 15 of
    // every 64, and tokens 2 l and 2 l + 1: `left` at these lines, `right` at the columns of this group.
    char *line[2], *line_scales[2];
    uint2 old_scales[2];
    u32 state[2][2][4], right[2][16];
    float decay[2][16], left[2][2];
    UNROLL for (int s = 0; s < 2; s++) {
        const int at = lines + g + 8 * s;
        char* row = rows.first + (at >> 1) * INT8_ROW;
        line[s] = row + (at & 1) * DIM + 16 * l, line_scales[s] = row + 2 * DIM + (at & 1) * 8;
        old_scales[s] = *(const uint2*)line_scales[s];
        UNROLL for (int h = 0; h < 2; h++) load(state[s][h], line[s] + 64 * h);
    }
    UNROLL for (int h = 0; h < 2; h++)
        UNROLL for (int k = 0; k < 16; k += 4) load_floats(&decay[h][k], channels.decay + 16 * l + 64 * h + k);
    UNROLL for (int n = 0; n < 2; n++) {
        const char* from = rows.token(2 * l + n);
        const bool here = channels.tokens >> (2 * l + n) & 1;  // if not, anything may be there
        const float scale = here ? real((u32) * (const u16*)(from + DIM + 2 * (lines >> 5)) << 16) : 0.f;
        UNROLL for (int s = 0; s < 2; s++) left[n][s] = (float)*(const signed char*)(from + lines + g + 8 * s) * scale;
        UNROLL for (int k = 0; k < 16; k += 4) {
            load(&right[n][k], from + TOKEN_RIGHT + 128 * (k >> 3) + 4 * (k & 7) + 32 * (g >> 1));
            UNROLL for (int i = 0; i < 4; i++) right[n][k + i] &= here ? ~0u : 0u;
        }
    }

    // `left` as a sum of two bfloat16 numbers.
    u32 a[4];
    UNROLL for (int s = 0; s < 2; s++) {
        const u32 upper0 = bits(left[0][s]) & 0xffff0000, upper1 = bits(left[1][s]) & 0xffff0000;
        a[s] = bytes(upper0, upper1, 0x7632);
        a[2 + s] = bytes(bits(left[0][s] - real(upper0)) + 0x8000, bits(left[1][s] - real(upper1)) + 0x8000, 0x7632);
    }
    Random random = {pool.seed ^ (member * 0x85ebca6b + blockIdx.y * 0xc2b2ae35 + lines * 32 + t) * 0x27d4eb2f};
    u32 new_scales[2][2];
    UNROLL for (int h = 0; h < 2; h++) {
        float made[2][16];
        UNROLL for (int k = 0; k < 8; k++) {
            const u32 b = bytes(right[0][8 * h + k], right[1][8 * h + k], g & 1 ? 0x7632 : 0x5410);
            float c[4] = {0, 0, 0, 0};
            mma_bf16(c, a[0], a[1], a[2], a[3], b, b);
            UNROLL for (int s = 0; s < 2; s++) made[s][2 * k] = c[2 * s], made[s][2 * k + 1] = c[2 * s + 1];
        }
        UNROLL for (int s = 0; s < 2; s++) {
            const u32 both = h ? old_scales[s].y : old_scales[s].x;
            const Step step(real(l & 2 ? both & 0xffff0000 : both << 16));
            float* x = made[s];
            UNROLL for (int k = 0; k < 16; k += 4) {
                const u32 old = state[s][h][k >> 2] ^ FLIP;
                x[k] = (x[k] + step.number<0>(old)) * decay[h][k];
                x[k + 1] = (x[k + 1] + step.number<1>(old)) * decay[h][k + 1];
                x[k + 2] = (x[k + 2] + step.number<2>(old)) * decay[h][k + 2];
                x[k + 3] = (x[k + 3] + step.number<3>(old)) * decay[h][k + 3];
            }
            float most = largest_of(x);
            most = fmaxf(most, __shfl_sync(ALL, most, t ^ 1));
            const float scale = scale_of(most), per_step = reciprocal(scale);
            new_scales[s][h] = bits(scale);
            u32 numbers[4];
            UNROLL for (int k = 0; k < 4; k++) numbers[k] = narrow(&x[4 * k], per_step, random.next());
            store(line[s] + 64 * h, numbers);
        }
    }
    UNROLL for (int s = 0; s < 2; s++) {
        const u32 mine = bytes(new_scales[s][0], new_scales[s][1], 0x7632);  // of columns 32 (l / 2) and + 64
        const u32 others = __shfl_sync(ALL, mine, t ^ 2);
        if (l == 0) *(uint2*)line_scales[s] = make_uint2(bytes(mine, others, 0x5410), bytes(mine, others, 0x7632));
    }
}

extern "C" __global__ void dense(ARGUMENTS) { fold(POOL); }
#endif
