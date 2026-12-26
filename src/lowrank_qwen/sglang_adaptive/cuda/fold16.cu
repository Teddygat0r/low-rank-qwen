// The write-back of states of rank 16 with a buffer of 4 or 8 tokens: `fold.cu` for 24 rows. One warp folds one state.
//
// The rows form three blocks of 8. In every product a thread has rows g, g + 8 and g + 16, or rows 2 l and 2 l + 1 of
// each block.
#include "cut16.h"
#include "rows.h"

constexpr int R = 16;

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

struct Space {
    Cut16Space cut;
    float weight[24];
#if KDA
    float inverse[24];  // see `LowRankSpace` in `fold.cu`
#endif
};

template <int P>
FN void fold(const Pool& pool) {
    __shared__ Space sm;
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int member = blockIdx.y, slot = pool.slots[blockIdx.x];
    const int64_t base = (int64_t)slot * pool.slot_rows;
    const int64_t first_row = pool.first_rows[member];
    char* first = pool.rows + (first_row + base) * ROW;
    const int64_t to_buffer = pool.buffer_rows[member] - first_row - R;  // may be layers away, so gigabytes
    auto row = [&](int n) { return first + (n < R ? n : n < R + P ? n + to_buffer : 0) * ROW; };

#if KDA
    const Channels channels(pool, member, slot);
#else
    const float total = Weights<P>::read(pool.totals + (pool.states[member] + (int64_t)slot * pool.heads) * P, t - R);
#endif
    u32 rows_here;  // a bit for each row that exists; buffers are hardly ever not full
    auto clear = [&](u32* numbers, int count, int n) {
        const u32 mask = rows_here >> n & 1 ? ~0u : 0u;
        UNROLL for (int k = 0; k < count; k++) keep(numbers[k], mask);
    };
    bool all_here;

    // The overlaps of the rows. A thread has 8 columns of every 32.
    UNROLL for (int turn = 0; turn < 2; turn++) {
        const int side = KDA ? 1 - turn : turn;  // in KDA the weights of `left` are the lengths of `right`
        u32 x[3][16];
        UNROLL for (int s = 0; s < 3; s++)
            UNROLL for (int k = 0; k < 16; k += 4) load(&x[s][k], row(g + 8 * s) + side * 2 * DIM + 16 * l + 16 * k);
#if KDA
        if (side == 1) {
            rows_here = (1u << R) - 1 | (channels.tokens & (1u << P) - 1) << R;
            all_here = rows_here == (u32)((1 << (R + P)) - 1);
        }
#else
        if (side == 0) {
            const Weights<P> weights(total);
            const float weight = t < R ? weights.stored : t < R + P ? weights.token : 0.f;
            if (t < 24) sm.weight[t] = weight;
            rows_here = __reduce_or_sync(ALL, t < R || weight > 0 ? 1u << t : 0u);
            all_here = rows_here == (u32)((1 << (R + P)) - 1);  // rows from there on are copies of row 0 without weight
            __syncwarp();
        }
#endif
        if (!all_here) UNROLL for (int s = 0; s < 3; s++) clear(x[s], 16, g + 8 * s);
#if KDA
        if (side == 1) {
            float decay[4][8];
            UNROLL for (int k = 0; k < 4; k++) load_decay(decay[k], channels.decay, 8 * l + 32 * k);
            UNROLL for (int s = 0; s < 3; s++)
                UNROLL for (int k = 0; k < 16; k++) x[s][k] = decayed(x[s][k], &decay[k >> 2][2 * (k & 3)]);
        }
#endif
        float c[3][4] = {};
        UNROLL for (int pair = 0; pair < 3; pair++) {
            const u32 *a = x[pair], *b = x[(pair + 1) % 3];
            UNROLL for (int k = 0; k < 16; k += 2) mma_bf16(c[pair], a[k], b[k], a[k + 1], b[k + 1], a[k], a[k + 1]);
            if (side == 0) {
                const float w0 = sm.weight[8 * pair + g], w1 = sm.weight[8 * ((pair + 1) % 3) + g];
                const Pair w = *(const Pair*)&sm.weight[8 * pair + 2 * l];
                c[pair][0] *= w0 * w.x, c[pair][1] *= w0 * w.y, c[pair][2] *= w1 * w.x, c[pair][3] *= w1 * w.y;
            }
        }
#if KDA
        if (side == 1) {
            if (l == g >> 1)  // this thread has the diagonal
                UNROLL for (int s = 0; s < 3; s++)
                    unit_length(c[s][g & 1], 8 * s + g < R + P, sm.weight[8 * s + g], sm.inverse[8 * s + g]);
            __syncwarp();
            UNROLL for (int pair = 0; pair < 3; pair++) {
                const float w0 = sm.inverse[8 * pair + g], w1 = sm.inverse[8 * ((pair + 1) % 3) + g];
                const Pair w = *(const Pair*)&sm.inverse[8 * pair + 2 * l];
                c[pair][0] *= w0 * w.x, c[pair][1] *= w0 * w.y, c[pair][2] *= w1 * w.x, c[pair][3] *= w1 * w.y;
            }
        }
#endif
        store_overlaps(sm.cut.overlaps[side], c, g, l);
    }
    __syncwarp();

    cut16<R, P, false>(sm.cut, t);

    // The new rows 2 l, 2 l + 1, 2 l + 8 and 2 l + 9. A thread has 16 columns of each side.
    Random random = {pool.seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + t) * 0x27d4eb2f};
    UNROLL for (int side = 0; side < 2; side++) {
        u32 y[3][2][8];
        UNROLL for (int s = 0; s < 3; s++)
            UNROLL for (int n = 0; n < 2; n++) {
                const char* from = row(8 * s + 2 * l + n) + side * 2 * DIM + 16 * g;
                UNROLL for (int k = 0; k < 8; k += 4) load(&y[s][n][k], from + 32 * k);
            }
        if (!all_here) UNROLL for (int s = 0; s < 3; s++)
            UNROLL for (int n = 0; n < 2; n++) clear(y[s][n], 8, 8 * s + 2 * l + n);
#if KDA
        if (side == 1) {
            float decay[2][8];
            UNROLL for (int k = 0; k < 2; k++) load_decay(decay[k], channels.decay, 8 * g + 64 * k);
            UNROLL for (int s = 0; s < 3; s++)
                UNROLL for (int n = 0; n < 2; n++)
                    UNROLL for (int k = 0; k < 8; k++)
                        y[s][n][k] = decayed(y[s][n][k], &decay[k >> 2][2 * (k & 3)]);
        }
#endif
        u32 upper[2][3], lower[2][3];  // the weights as sums of two bfloat16 numbers
        UNROLL for (int h = 0; h < 2; h++)
            UNROLL for (int s = 0; s < 3; s++) {
                u32 high[2], low[2];
                UNROLL for (int n = 0; n < 2; n++) {
                    const int old = 8 * s + 2 * l + n;
                    const float to = sm.cut.to[side][2 * h + (g >> 2)][old][g & 3] * (side ? RIGHT_WEIGHT(old) : sm.weight[old]);
                    high[n] = bits(to) & 0xffff0000, low[n] = bits(to - real(high[n])) + 0x8000;
                }
                upper[h][s] = bytes(high[0], high[1], 0x7632), lower[h][s] = bytes(low[0], low[1], 0x7632);
            }
        u32 made[2][2][8];
        UNROLL for (int k = 0; k < 8; k++) {
            u32 a[3][2];
            UNROLL for (int s = 0; s < 3; s++) {
                a[s][0] = bytes(y[s][0][k], y[s][1][k], 0x5410), a[s][1] = bytes(y[s][0][k], y[s][1][k], 0x7632);
            }
            UNROLL for (int h = 0; h < 2; h++) {
                float c[4] = {0, 0, 0, 0};
                mma_bf16(c, a[2][0], a[2][1], a[2][0], a[2][1], lower[h][2], upper[h][2]);  // both parts at once
                mma_bf16(c, a[0][0], a[0][1], a[1][0], a[1][1], lower[h][0], lower[h][1]);
                mma_bf16(c, a[0][0], a[0][1], a[1][0], a[1][1], upper[h][0], upper[h][1]);
                made[h][0][k] = round_pair(c[0], c[2], random.next());
                made[h][1][k] = round_pair(c[1], c[3], random.next());
            }
        }
        UNROLL for (int h = 0; h < 2; h++)
            UNROLL for (int n = 0; n < 2; n++)
                UNROLL for (int k = 0; k < 8; k += 4)
                    store(first + (8 * h + 2 * l + n) * ROW + side * 2 * DIM + 16 * g + 32 * k, &made[h][n][k]);
    }
}

// The same for int8, in f16. See `fold_low_rank_int8` for the units.
struct alignas(16) Int8Space {
    Cut16Space cut;
    u16 factor[2][4][24];  // f16 [side][group of 32 columns][row]: from bytes to scaled numbers; 0 for no row
    u32 top[2][64];        // the first row in f16: columns 16 n + 4 k + (0, 2) and + (1, 3)
    u16 scales[16][2][4];  // of the new rows
};

template <int P>
FN void fold_int8(const Pool& pool) {
    __shared__ Int8Space sm;
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int member = blockIdx.y, slot = pool.slots[blockIdx.x];
    const int64_t base = (int64_t)slot * pool.slot_rows;
    const int64_t first_row = pool.first_rows[member];
    char* first = pool.rows + (first_row + base) * INT8_ROW;
    const int64_t to_buffer = pool.buffer_rows[member] - first_row - R;  // may be layers away, so gigabytes
    char* strongest = first + (pool.strongest_rows[member] - first_row) * INT8_ROW;
    auto row = [&](int n) { return first + (n < R ? n : n < R + P ? n + to_buffer : 0) * INT8_ROW; };

    // All reads first, so that they wait for memory together. For the overlaps, a thread has 16 columns of every 64.
    const int half = t >> 4, me = t & 15;
    const float total = Weights<P>::read(pool.totals + (pool.states[member] + (int64_t)slot * pool.heads) * P, t - R);
    const uint4 pairs = *(const uint4*)(row(t) + 2 * DIM);
    const uint4 numbers = *(const uint4*)((half ? strongest : first) + 16 * me);
    u32 raw[2][3][2][4];
    UNROLL for (int s = 0; s < 3; s++) {
        const char* from = row(g + 8 * s) + 16 * l;
        UNROLL for (int side = 0; side < 2; side++)
            UNROLL for (int h = 0; h < 2; h++) load(raw[side][s][h], from + side * DIM + 64 * h);
    }

    Random random = {pool.seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + t) * 0x27d4eb2f};
    float unit;
    {
        const Weights<P> weights(total);
        const float weight = t == 0 ? 0.f : t < R ? weights.stored : t < R + P ? weights.token : 0.f;
        const bool here = weight > 0;
        const u32 raw_scales[4] = {pairs.x, pairs.y, pairs.z, pairs.w};
        float s[2][4];
        UNROLL for (int q = 0; q < 8; q++)
            s[q >> 2][q & 3] = here ? real(q & 1 ? raw_scales[q >> 1] & 0xffff0000 : raw_scales[q >> 1] << 16) : 0.f;
        const float x[8] = {real(numbers.x << 16), real(numbers.x & 0xffff0000), real(numbers.y << 16),
                            real(numbers.y & 0xffff0000), real(numbers.z << 16), real(numbers.z & 0xffff0000),
                            real(numbers.w << 16), real(numbers.w & 0xffff0000)};
        // `right` gets a power of two for each row, whose inverse goes to `left`.
        const float most_left = larger(s[0][0], s[0][1], s[0][2], s[0][3]);
        const float most_right = fmaxf(larger(s[1][0], s[1][1], s[1][2], s[1][3]), 1e-20f);
        const float row_unit = inverse_power_above(most_right) * (LARGEST_FACTOR / BYTE), back = reciprocal(row_unit);
        const float strongest_left =
            half ? 0.f : fmaxf(larger(x[0], x[1], x[2], x[3]), larger(x[4], x[5], x[6], x[7])) * weights.stored;
        const float strength = fmaxf(most_left * weight * back, strongest_left * (4 / 128.f));
        const u32 largest = __reduce_max_sync(ALL, bits(fmaxf(strength, 1e-30f)));
        const float to_unit = inverse_power_above(real(largest)) * (LARGEST_FACTOR / BYTE);
        unit = reciprocal(to_unit);
        UNROLL for (int side = 0; side < 2; side++) {
            const float factor = BYTE * (side ? row_unit : weight * to_unit * back);
            UNROLL for (int q = 0; q < 4; q += 2) {
                const u32 both = round_factors(s[side][q] * factor, s[side][q + 1] * factor, random.next());
                if (t < 24) sm.factor[side][q][t] = both, sm.factor[side][q + 1][t] = both >> 16;
            }
        }
        const float scale = half ? 0.25f : 4 * weights.stored * to_unit;
        u32 top[4];
        UNROLL for (int k = 0; k < 4; k++) {
            const int at = 4 * (k >> 1) + (k & 1);
            top[k] = round_factors(x[at] * scale, x[at + 2] * scale, random.next());
        }
        store((char*)&sm.top[half][4 * me], top);
        __syncwarp();
    }

    const Unpack unpack;
    UNROLL for (int side = 0; side < 2; side++) {
        float c[3][4] = {};
        UNROLL for (int h = 0; h < 2; h++) {
            u32 x[3][8];
            UNROLL for (int s = 0; s < 3; s++) {
                const u32 factor = sm.factor[side][2 * h + (l >> 1)][g + 8 * s];
                const Scale scale(factor | factor << 16);
                UNROLL for (int k = 0; k < 4; k++) {
                    x[s][2 * k] = scale(unpack.even(raw[side][s][h][k]));
                    x[s][2 * k + 1] = scale(unpack.odd(raw[side][s][h][k]));
                }
            }
            if (g == 0) UNROLL for (int k = 0; k < 8; k += 4)
                load(&x[0][k], (const char*)&sm.top[side][8 * (l + 4 * h) + k]);
            UNROLL for (int pair = 0; pair < 3; pair++) {
                const u32 *a = x[pair], *b = x[(pair + 1) % 3];
                UNROLL for (int k = 0; k < 8; k += 2) mma_f16(c[pair], a[k], b[k], a[k + 1], b[k + 1], a[k], a[k + 1]);
            }
        }
        store_overlaps(sm.cut.overlaps[side], c, g, l);
    }
    __syncwarp();

    cut16<R, P, true>(sm.cut, t);

    // The new rows, 2 l and 2 l + 1 (h = 0) or + 8 (h = 1) in the lower and upper half of a register. A thread has 16
    // columns of each side.
    UNROLL for (int s = 0; s < 3; s++)
        UNROLL for (int i = 0; i < 2; i++) {
            const char* from = row(8 * s + 2 * l + i) + 16 * g;
            UNROLL for (int side = 0; side < 2; side++) load(raw[side][s][i], from + side * DIM);
        }
    // The first row is not in int8.
    const u32 pick_low = l == 0 ? 0x7610 : 0x7654, pick_high = l == 0 ? 0x7632 : 0x7654;
    u32 noise[4] = {random.next()}, more_noise = random.next();
    UNROLL for (int k = 1; k < 4; k++) noise[k] = noise[k - 1], step(noise[k], FACTOR_A);
    UNROLL for (int side = 0; side < 2; side++) {
        u32 top[8], c[2][2][8] = {};
        load(top, (const char*)&sm.top[side][8 * g]), load(top + 4, (const char*)&sm.top[side][8 * g + 4]);
        u32 by[2][3];  // rounded at random, so one part of 11 bits does
        UNROLL for (int h = 0; h < 2; h++)
            UNROLL for (int s = 0; s < 3; s++) {
                const auto& to = sm.cut.to[side][2 * h + (g >> 2)];
                by[h][s] = round_factors(to[8 * s + 2 * l][g & 3], to[8 * s + 2 * l + 1][g & 3], random.next());
            }
        u32 a[3][2][8];  // [block of old rows][columns + 0 or + 2]
        UNROLL for (int s = 0; s < 3; s++) {
            const Scale scale(*(const u32*)&sm.factor[side][g >> 1][8 * s + 2 * l]);
            UNROLL for (int k = 0; k < 4; k++) {
                const u32 x = bytes(raw[side][s][0][k], raw[side][s][1][k], 0x5410);
                const u32 y = bytes(raw[side][s][0][k], raw[side][s][1][k], 0x7632);
                a[s][0][2 * k] = scale(unpack.even(x)), a[s][0][2 * k + 1] = scale(unpack.odd(x));
                a[s][1][2 * k] = scale(unpack.even(y)), a[s][1][2 * k + 1] = scale(unpack.odd(y));
            }
        }
        UNROLL for (int k = 0; k < 8; k++) {
            const u32 low = bytes(top[k], a[0][0][k], pick_low), high = bytes(top[k], a[0][1][k], pick_high);
            UNROLL for (int h = 0; h < 2; h++) {
                mma_f16(c[h][0][k], c[h][1][k], low, high, a[1][0][k], a[1][1][k], by[h][0], by[h][1]);
                mma_f16(c[h][0][k], c[h][1][k], a[2][0][k], a[2][1][k], by[h][2]);
            }
        }
        const float in_unit = side ? 1.f : unit;
        UNROLL for (int h = 0; h < 2; h++) {
            u32 most = 0;
            UNROLL for (int n = 0; n < 2; n++) {
                const u32* x = c[h][n];
                const u32 some = larger_f16(larger_f16(larger_f16(x[0], x[1]), larger_f16(x[2], x[3])),
                                            larger_f16(larger_f16(x[4], x[5]), larger_f16(x[6], x[7])));
                most = n ? larger_f16(most, some) : some;
            }
            most = larger_f16(most, __shfl_sync(ALL, most, t ^ 4));
            const float scale[2] = {scale_for(low_f16(most) * in_unit), scale_for(high_f16(most) * in_unit)};
            const u32 factors = round_factors(in_unit * STEP * reciprocal(scale[0]),
                                              in_unit * STEP * reciprocal(scale[1]), random.next());
            if (!(g & 1))
                UNROLL for (int n = 0; n < 2; n++) sm.scales[8 * h + 2 * l + n][side][g >> 1] = bits(scale[n]) >> 16;
            u32 made[2][4];
            UNROLL for (int k = 0; k < 4; k++) {
                const u32 more = step(more_noise, FACTOR_B);
                u32 i[2];
                UNROLL for (int n = 0; n < 2; n++)
                    i[n] = bytes(round_f16(c[h][n][2 * k], factors, noise[2 * n], more),
                                 round_f16(c[h][n][2 * k + 1], factors, noise[2 * n + 1], more), 0x6240);
                made[0][k] = bytes(i[0], i[1], 0x5410), made[1][k] = bytes(i[0], i[1], 0x7632);
            }
            UNROLL for (int n = 0; n < 2; n++) {
                const int to = 8 * h + 2 * l + n;
                if (to > 0) store(first + to * INT8_ROW + side * DIM + 16 * g, made[n]);
            }
        }
        if (l == 0) UNROLL for (int k = 0; k < 8; k += 4) {
            u32 row0[4];
            UNROLL for (int i = 0; i < 4; i++) row0[i] = bytes(c[0][0][k + i], c[0][1][k + i], 0x5410);
            store((char*)&sm.top[side][8 * g + k], row0);
        }
    }
    __syncwarp();
    if (t > 0 && t < R) {
        u32 new_scales[4];
        load(new_scales, (const char*)sm.scales[t]), store(first + t * INT8_ROW + 2 * DIM, new_scales);
    }
    // The first new row.
    const float in_unit = half ? 1.f : unit;
    u32 x[4], made[4];
    load(x, (const char*)&sm.top[half][4 * me]);
    UNROLL for (int k = 0; k < 4; k += 2) {
        made[k] = round_pair(low_f16(x[k]) * in_unit, low_f16(x[k + 1]) * in_unit, random.next());
        made[k + 1] = round_pair(high_f16(x[k]) * in_unit, high_f16(x[k + 1]) * in_unit, random.next());
    }
    store((half ? strongest : first) + 16 * me, made);
}

#ifndef LIMIT
#define LIMIT 128
#endif
extern "C" __global__ __maxnreg__(LIMIT) void rank_16_bf16(ARGUMENTS) { fold<PERIOD>(POOL); }
#if !KDA
extern "C" __global__ __maxnreg__(LIMIT) void rank_16_int8(ARGUMENTS) { fold_int8<PERIOD>(POOL); }
#endif
