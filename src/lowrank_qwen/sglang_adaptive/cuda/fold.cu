// The periodic write-back of `DelayedStore` in plain CUDA: `delayed._fold_kernel` (rule `rebasis`) and
// `delayed._fold_dense_kernel`, for bfloat16 and int8. The layout of the pool is described there.
//
// One warp folds one low-rank state. It reads the rows twice, once for their overlaps and once to form the new
// rows, because the two products want them in different places; the second time they come from a cache.
#include "cut.h"
#include "half.h"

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

// How much the stored state counts, and token `n`: `delayed._weights`. Every thread asks for one n, and reads its total
// early, together with the other numbers it needs.
template <int P>
struct Weights {
    float stored, token;
    FN static float read(const float* totals, int n) { return n >= 0 && n < P ? totals[n] : INFINITY; }
    FN explicit Weights(float total) {
        // Totals only fall from 0, and as unsigned integers the most negative number is the largest.
        const u32 lowest = __reduce_max_sync(ALL, bits(total));
        const float last = lowest >> 31 ? real(lowest) : 0.f;
        stored = expf(last), token = expf(last - total);
    }
    // The weight of any token, 0 from P on, if thread n asked for token n. All threads must call this, also those that
    // need no weight: the shuffle waits for them.
    FN float of(int n) const { return __shfl_sync(ALL, token, n); }
};

FN void load(u32* to, const char* from) {  // 16 bytes
    const uint4 x = *(const uint4*)from;
    to[0] = x.x, to[1] = x.y, to[2] = x.z, to[3] = x.w;
}

FN void store(char* to, const u32* from) { *(uint4*)to = make_uint4(from[0], from[1], from[2], from[3]); }

struct LowRankSpace {
    CutSpace cut;
    Coefficients to;
    float weight[16];
};

template <int R, int P>
FN void fold_low_rank(const Pool& pool) {
    __shared__ LowRankSpace sm;
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int member = blockIdx.y, slot = pool.slots[blockIdx.x];
    const int64_t base = (int64_t)slot * pool.slot_rows;
    const int64_t first_row = pool.first_rows[member];
    char* first = pool.rows + (first_row + base) * ROW;
    const int to_buffer = (int)(pool.buffer_rows[member] - first_row) - R;  // rows of a slot are close to each other
    auto row = [&](int n) { return first + (n < R ? n : n < R + P ? n + to_buffer : 0) * ROW; };

    // All reads first, so that they wait for memory together. For the overlaps, a thread has 8 columns of every 32.
    constexpr int HALVES = R + P > 8 ? 2 : 1;
    const int me = t & 15, mine = (t + R) & 15;  // of the 16 rows: R stored ones, P tokens, and none
    const float total = Weights<P>::read(pool.totals + (pool.states[member] + (int64_t)slot * pool.heads) * P, me);
    u32 x[2][2][16] = {};
    UNROLL for (int s = 0; s < HALVES; s++) {
        const char* from = row(g + 8 * s) + 16 * l;
        UNROLL for (int side = 0; side < 2; side++)
            UNROLL for (int k = 0; k < 16; k += 4) load(&x[s][side][k], from + side * 2 * DIM + 16 * k);
    }
    u32 rows_here;  // a bit for each row that exists; buffers are hardly ever not full
    {
        const Weights<P> weights(total);
        const float weight = mine < R ? weights.stored : mine < R + P ? weights.token : 0.f;
        if (t < 16) sm.weight[mine] = weight;
        rows_here = __reduce_or_sync(ALL, mine < R || weight > 0 ? 1u << mine : 0u);
        __syncwarp();
    }
    // Rows from R + P on are then copies of row 0. They have no weight, and `cut` never keeps them.
    const bool all_here = rows_here == (u32)((1 << (R + P)) - 1);
    auto clear = [&](u32* numbers, int count, int n) {
        const u32 mask = rows_here >> n & 1 ? ~0u : 0u;
        UNROLL for (int k = 0; k < count; k++)  // in assembly, so that the compiler leaves it in its branch
            asm volatile("and.b32 %0, %0, %1;" : "+r"(numbers[k]) : "r"(mask));
    };

    // The overlaps of the rows.
    Gram G[2] = {};
    {
        if (!all_here) UNROLL for (int s = 0; s < HALVES; s++)
            UNROLL for (int side = 0; side < 2; side++) clear(x[s][side], 16, g + 8 * s);
        UNROLL for (int side = 0; side < 2; side++)
            UNROLL for (int half = 0; half < HALVES; half++) {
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
    u32 y[2][4][8] = {};
    UNROLL for (int n = 0; n < 2 * HALVES; n++) {
        const char* from = row(old[n]) + 16 * g;
        UNROLL for (int side = 0; side < 2; side++)
            UNROLL for (int k = 0; k < 8; k += 4) load(&y[side][n][k], from + side * 2 * DIM + 32 * k);
    }
    if (!all_here) UNROLL for (int side = 0; side < 2; side++)
        UNROLL for (int n = 0; n < 2 * HALVES; n++) clear(y[side][n], 8, old[n]);
    UNROLL for (int side = 0; side < 2; side++) {
        // The weights as sums of two bfloat16 numbers.
        u32 upper[4], lower[4];
        UNROLL for (int n = 0; n < 4; n++) {
            const float to = sm.to[g][side][old[n]] * (side ? 1.f : sm.weight[old[n]]);
            upper[n] = bits(to) & 0xffff0000;
            lower[n] = bits(to - real(upper[n])) + 0x8000;
        }
        const u32 b0 = bytes(upper[0], upper[1], 0x7632), b1 = bytes(upper[2], upper[3], 0x7632);
        const u32 b2 = bytes(lower[0], lower[1], 0x7632), b3 = bytes(lower[2], lower[3], 0x7632);
        u32 made[2][8];
        UNROLL for (int k = 0; k < 8; k++) {
            const u32 y0 = y[side][0][k], y1 = y[side][1][k], y2 = y[side][2][k], y3 = y[side][3][k];
            const u32 a0 = bytes(y0, y1, 0x5410), a1 = bytes(y0, y1, 0x7632);
            const u32 a2 = bytes(y2, y3, 0x5410), a3 = bytes(y2, y3, 0x7632);
            float c[4] = {0, 0, 0, 0};
            mma_bf16(c, a0, a1, a2, a3, b2, b3);
            mma_bf16(c, a0, a1, a2, a3, b0, b1);
            made[0][k] = round_pair(c[0], c[2], random.next());
            made[1][k] = round_pair(c[1], c[3], random.next());
        }
        UNROLL for (int n = 0; n < 2; n++)
            if (2 * l + n < R)
                UNROLL for (int k = 0; k < 8; k += 4)
                    store(first + (2 * l + n) * ROW + side * 2 * DIM + 16 * g + 32 * k, &made[n][k]);
    }
}

// A dense state: `state * stored + sum_n token_n left_n right_n^T`. A block has 16 of its 128 lines.
template <int P>
FN void fold_dense(const Pool& pool) {
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int lines = 16 * blockIdx.x, slot = pool.slots[blockIdx.y], member = blockIdx.z;
    const int64_t base = (int64_t)slot * pool.slot_rows;
    char* first = pool.rows + (pool.first_rows[member] + base) * ROW;
    const char* buffer = pool.rows + (pool.buffer_rows[member] + base) * ROW;

    // All reads first, so that they wait for memory together. Lines g and g + 8 of the block, columns 8 l to 8 l + 7 of
    // every 32, and tokens 2 l and 2 l + 1: `left` at these lines, `right` at the columns of this group.
    const float total = Weights<P>::read(pool.totals + (pool.states[member] + (int64_t)slot * pool.heads) * P, t);
    char* line[2] = {first + (lines + g) * 2 * DIM + 16 * l, first + (lines + g + 8) * 2 * DIM + 16 * l};
    u32 state[2][16], right[2][16];
    float left[2][2];
    UNROLL for (int s = 0; s < 2; s++)
        UNROLL for (int k = 0; k < 16; k += 4) load(&state[s][k], line[s] + 16 * k);
    UNROLL for (int n = 0; n < 2; n++) {
        const char* from = buffer + (2 * l + n < P ? 2 * l + n : 0) * ROW;
        UNROLL for (int s = 0; s < 2; s++)
            left[n][s] = real((u32) * (const u16*)(from + 2 * (lines + g + 8 * s)) << 16);
        UNROLL for (int k = 0; k < 16; k += 4) load(&right[n][k], from + 2 * DIM + 16 * k + 16 * (g >> 1));
    }

    const Weights<P> weights(total);
    float weight[2];
    UNROLL for (int n = 0; n < 2; n++) weight[n] = weights.of(2 * l + n);
    const bool here[2] = {weight[0] > 0, weight[1] > 0};
    if (!(here[0] && here[1])) UNROLL for (int n = 0; n < 2; n++) {  // what is there may be anything
        const u32 mask = here[n] ? ~0u : 0u;
        UNROLL for (int s = 0; s < 2; s++) left[n][s] = here[n] ? left[n][s] : 0.f;
        UNROLL for (int k = 0; k < 16; k++) right[n][k] &= mask;
    }
    Random random = {pool.seed ^ (member * 0x85ebca6b + blockIdx.y * 0xc2b2ae35 + lines * 32 + t) * 0x27d4eb2f};
    // `left`, with the weights, as a sum of two bfloat16 numbers.
    u32 a[4];
    UNROLL for (int s = 0; s < 2; s++) {
        const float x0 = left[0][s] * weight[0], x1 = left[1][s] * weight[1];
        const u32 upper0 = bits(x0) & 0xffff0000, upper1 = bits(x1) & 0xffff0000;
        a[s] = bytes(upper0, upper1, 0x7632);
        a[2 + s] = bytes(bits(x0 - real(upper0)) + 0x8000, bits(x1 - real(upper1)) + 0x8000, 0x7632);
    }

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

// The same for int8, in f16. The rows are scaled so that no number is above 1 / 4 and `left right^T` changes by one
// factor only, `unit`. The first row, the strongest direction, is in bfloat16 in the pool.
struct alignas(16) Int8Space {
    CutSpace cut;
    Coefficients to;
    u16 factor[2][4][16];     // f16 [side][group of 32 columns][row]: from bytes to scaled numbers; 0 for no row
    u32 top[2][64];           // the first row in f16: columns 16 n + 4 k + (0, 2) and + (1, 3)
    u16 scales[8][2][4];      // of the new rows
};

template <int R, int P>
FN void fold_low_rank_int8(const Pool& pool) {
    __shared__ Int8Space sm;
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int member = blockIdx.y, slot = pool.slots[blockIdx.x];
    const int64_t base = (int64_t)slot * pool.slot_rows;
    const int64_t first_row = pool.first_rows[member];
    char* first = pool.rows + (first_row + base) * INT8_ROW;
    const int to_buffer = (int)(pool.buffer_rows[member] - first_row) - R;  // rows of a slot are close to each other
    char* strongest = first + (int)(pool.strongest_rows[member] - first_row) * INT8_ROW;
    auto row = [&](int n) { return first + (n < R ? n : n < R + P ? n + to_buffer : 0) * INT8_ROW; };

    // All reads first, so that they wait for memory together. For the overlaps, a thread has 16 columns of every 64.
    constexpr int HALVES = R + P > 8 ? 2 : 1;
    const int side = t >> 4, me = t & 15, n = (t + R) & 15;
    const float total = Weights<P>::read(pool.totals + (pool.states[member] + (int64_t)slot * pool.heads) * P, me);
    const uint2 pairs = *(const uint2*)(row(n) + 2 * DIM + 8 * side);
    const uint4 numbers = *(const uint4*)((side ? strongest : first) + 16 * me);
    u32 raw[2][2][2][4] = {};
    UNROLL for (int s = 0; s < HALVES; s++) {
        const char* from = row(g + 8 * s) + 16 * l;
        UNROLL for (int side = 0; side < 2; side++)
            UNROLL for (int h = 0; h < 2; h++) load(raw[side][s][h], from + side * DIM + 64 * h);
    }

    Random random = {pool.seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + t) * 0x27d4eb2f};
    float unit;
    {
        const Weights<P> weights(total);
        const float weight = n == 0 ? 0.f : n < R ? weights.stored : n < R + P ? weights.token : 0.f;
        const bool here = weight > 0;
        const float s[4] = {here ? real(pairs.x << 16) : 0.f, here ? real(pairs.x & 0xffff0000) : 0.f,
                            here ? real(pairs.y << 16) : 0.f, here ? real(pairs.y & 0xffff0000) : 0.f};
        const float x[8] = {real(numbers.x << 16), real(numbers.x & 0xffff0000), real(numbers.y << 16),
                            real(numbers.y & 0xffff0000), real(numbers.z << 16), real(numbers.z & 0xffff0000),
                            real(numbers.w << 16), real(numbers.w & 0xffff0000)};
        // `right` gets a power of two for each row, whose inverse goes to `left`.
        const float most = fmaxf(larger(s[0], s[1], s[2], s[3]), 1e-20f);
        const float mine = inverse_power_above(most) * (LARGEST_FACTOR / BYTE);
        const float row_unit = __shfl_sync(ALL, mine, me + 16);
        const float strongest_left =
            fmaxf(larger(x[0], x[1], x[2], x[3]), larger(x[4], x[5], x[6], x[7])) * weights.stored;
        const float strength = side ? 0.f : fmaxf(most * weight * reciprocal(row_unit), strongest_left * (4 / 128.f));
        const u32 largest = __reduce_max_sync(ALL, bits(fmaxf(strength, 1e-30f)));
        const float to_unit = inverse_power_above(real(largest)) * (LARGEST_FACTOR / BYTE);
        unit = reciprocal(to_unit);
        const float factor = BYTE * (side ? mine : weight * to_unit * reciprocal(row_unit));
        UNROLL for (int q = 0; q < 4; q += 2) {
            const u32 both = round_factors(s[q] * factor, s[q + 1] * factor, random.next());
            sm.factor[side][q][n] = both, sm.factor[side][q + 1][n] = both >> 16;
        }
        const float scale = side ? 0.25f : 4 * weights.stored * to_unit;
        u32 top[4];
        UNROLL for (int k = 0; k < 4; k++) {  // these have 8 bits, so a decay very close to 1 would be lost here too
            const int at = 4 * (k >> 1) + (k & 1);
            top[k] = round_factors(x[at] * scale, x[at + 2] * scale, random.next());
        }
        store((char*)&sm.top[side][4 * me], top);
        __syncwarp();
    }

    const Unpack unpack;
    Gram G[2] = {};
    {
        UNROLL for (int side = 0; side < 2; side++) {
            u32 x[2][16] = {};
            UNROLL for (int s = 0; s < HALVES; s++)
                UNROLL for (int h = 0; h < 2; h++) {
                    const u32 factor = sm.factor[side][2 * h + (l >> 1)][g + 8 * s];
                    const Scale scale(factor | factor << 16);
                    UNROLL for (int k = 0; k < 4; k++) {
                        x[s][8 * h + 2 * k] = scale(unpack.even(raw[side][s][h][k]));
                        x[s][8 * h + 2 * k + 1] = scale(unpack.odd(raw[side][s][h][k]));
                    }
                }
            if (g == 0) UNROLL for (int k = 0; k < 16; k += 4)
                load(&x[0][k], (const char*)&sm.top[side][8 * (l + 4 * (k >> 3)) + (k & 4)]);
            UNROLL for (int half = 0; half < HALVES; half++) {
                float c[4] = {0, 0, 0, 0};
                UNROLL for (int k = 0; k < 16; k += 2)
                    mma_f16(c, x[0][k], x[1][k], x[0][k + 1], x[1][k + 1], x[half][k], x[half][k + 1]);
                UNROLL for (int s = 0; s < 2; s++)
                    UNROLL for (int k = 0; k < 2; k++) G[side].at[s][2 * half + k] = c[2 * s + k];
            }
        }
    }

    cut<R, P, true>(sm.cut, G[0], G[1], sm.to, t);

    // The new rows, 2 l and 2 l + 1 in the lower and upper half of a register. A thread has 16 columns of each side.
    const int old[2] = {2 * l, 2 * l + 8};
    // The first row is not in int8.
    const u32 pick_low = l == 0 ? 0x7610 : 0x7654, pick_high = l == 0 ? 0x7632 : 0x7654;
    UNROLL for (int n = 0; n < HALVES; n++)
        UNROLL for (int i = 0; i < 2; i++) {
            const char* from = row(old[n] + i) + 16 * g;
            UNROLL for (int side = 0; side < 2; side++) load(raw[side][n][i], from + side * DIM);
        }
    u32 noise[4] = {random.next()}, more_noise = random.next();
    UNROLL for (int k = 1; k < 4; k++) noise[k] = noise[k - 1], step(noise[k], FACTOR_A);
    UNROLL for (int side = 0; side < 2; side++) {
        u32 upper[2], lower[2];
        UNROLL for (int n = 0; n < HALVES; n++) {
            const float2 to = *(const float2*)&sm.to[g][side][old[n]];
            upper[n] = to_f16(to.x, to.y);
            lower[n] = to_f16(to.x - low_f16(upper[n]), to.y - high_f16(upper[n]));
        }
        u32 top[8], c[2][8];
        load(top, (const char*)&sm.top[side][8 * g]), load(top + 4, (const char*)&sm.top[side][8 * g + 4]);
        u32 a[2][2][8];  // [old rows][columns + 0 or + 2]
        UNROLL for (int n = 0; n < HALVES; n++) {
            const Scale scale(*(const u32*)&sm.factor[side][g >> 1][old[n]]);
            UNROLL for (int k = 0; k < 4; k++) {
                const u32 x = bytes(raw[side][n][0][k], raw[side][n][1][k], 0x5410);
                const u32 y = bytes(raw[side][n][0][k], raw[side][n][1][k], 0x7632);
                a[n][0][2 * k] = scale(unpack.even(x)), a[n][0][2 * k + 1] = scale(unpack.odd(x));
                a[n][1][2 * k] = scale(unpack.even(y)), a[n][1][2 * k + 1] = scale(unpack.odd(y));
            }
        }
        UNROLL for (int k = 0; k < 8; k++) {
            a[0][0][k] = bytes(top[k], a[0][0][k], pick_low), a[0][1][k] = bytes(top[k], a[0][1][k], pick_high);
            c[0][k] = c[1][k] = 0;
            if (HALVES == 2) {
                mma_f16(c[0][k], c[1][k], a[0][0][k], a[0][1][k], a[1][0][k], a[1][1][k], lower[0], lower[1]);
                mma_f16(c[0][k], c[1][k], a[0][0][k], a[0][1][k], a[1][0][k], a[1][1][k], upper[0], upper[1]);
            } else {
                mma_f16(c[0][k], c[1][k], a[0][0][k], a[0][1][k], lower[0]);
                mma_f16(c[0][k], c[1][k], a[0][0][k], a[0][1][k], upper[0]);
            }
        }
        u32 most = 0;
        UNROLL for (int n = 0; n < 2; n++) {
            const u32 some = larger_f16(larger_f16(larger_f16(c[n][0], c[n][1]), larger_f16(c[n][2], c[n][3])),
                                        larger_f16(larger_f16(c[n][4], c[n][5]), larger_f16(c[n][6], c[n][7])));
            most = n ? larger_f16(most, some) : some;
        }
        most = larger_f16(most, __shfl_sync(ALL, most, t ^ 4));
        const float in_unit = side ? 1.f : unit;
        const float scale[2] = {scale_for(low_f16(most) * in_unit), scale_for(high_f16(most) * in_unit)};
        const u32 factors = round_factors(in_unit * STEP * reciprocal(scale[0]), in_unit * STEP * reciprocal(scale[1]),
                                          random.next());
        if (!(g & 1)) UNROLL for (int n = 0; n < 2; n++) sm.scales[2 * l + n][side][g >> 1] = bits(scale[n]) >> 16;
        u32 made[2][4];
        UNROLL for (int k = 0; k < 4; k++) {
            const u32 more = step(more_noise, FACTOR_B);
            u32 i[2];
            UNROLL for (int n = 0; n < 2; n++)
                i[n] = bytes(round_f16(c[n][2 * k], factors, noise[2 * n], more),
                             round_f16(c[n][2 * k + 1], factors, noise[2 * n + 1], more), 0x6240);
            made[0][k] = bytes(i[0], i[1], 0x5410), made[1][k] = bytes(i[0], i[1], 0x7632);
        }
        UNROLL for (int n = 0; n < 2; n++) {
            const int to = 2 * l + n;
            if (to > 0 && to < R) store(first + to * INT8_ROW + side * DIM + 16 * g, made[n]);
        }
        if (l == 0) UNROLL for (int k = 0; k < 8; k += 4) {
            u32 row0[4];
            UNROLL for (int i = 0; i < 4; i++) row0[i] = bytes(c[0][k + i], c[1][k + i], 0x5410);
            store((char*)&sm.top[side][8 * g + k], row0);
        }
    }
    __syncwarp();
    if (t > 0 && t < R) {
        u32 pairs[4];
        load(pairs, (const char*)sm.scales[t]), store(first + t * INT8_ROW + 2 * DIM, pairs);
    }
    // The first new row.
    const float in_unit = side ? 1.f : unit;
    u32 x[4], made[4];
    load(x, (const char*)&sm.top[side][4 * me]);
    UNROLL for (int k = 0; k < 4; k += 2) {
        made[k] = round_pair(low_f16(x[k]) * in_unit, low_f16(x[k + 1]) * in_unit, random.next());
        made[k + 1] = round_pair(high_f16(x[k]) * in_unit, high_f16(x[k + 1]) * in_unit, random.next());
    }
    store((side ? strongest : first) + 16 * me, made);
}

// A dense state in int8, 32 of its 128 lines per block, in f16. Two lines share a row of the pool.
template <int P>
FN void fold_dense_int8(const Pool& pool) {
    const int t = threadIdx.x, g = t >> 2, l = t & 3;
    const int lines = 32 * blockIdx.x, slot = pool.slots[blockIdx.y], member = blockIdx.z;
    const int64_t base = (int64_t)slot * pool.slot_rows;
    char* first = pool.rows + (pool.first_rows[member] + base) * INT8_ROW;
    const char* buffer = pool.rows + (pool.buffer_rows[member] + base) * INT8_ROW;

    // All reads first, so that they wait for memory together. This thread has lines g + 8 i of the block, and of every
    // 64 columns those from 16 l on.
    const float total = Weights<P>::read(pool.totals + (pool.states[member] + (int64_t)slot * pool.heads) * P, t);
    char *line[4], *line_scales[4];
    uint2 old_scales[4];
    u32 state[4][2][4];
    UNROLL for (int i = 0; i < 4; i++) {
        const int at = lines + g + 8 * i;
        char* row = first + (at >> 1) * INT8_ROW;
        line[i] = row + (at & 1) * DIM + 16 * l, line_scales[i] = row + 2 * DIM + (at & 1) * 8;
        old_scales[i] = *(const uint2*)line_scales[i];
        UNROLL for (int h = 0; h < 2; h++) load(state[i][h], line[i] + 64 * h);
    }
    // Tokens 2 l and 2 l + 1: `left` at these lines, and `right` in 16 columns of every 64.
    int left[2][4];
    u32 right[2][2][4], left_scales[2];
    uint2 right_scales[2];
    UNROLL for (int n = 0; n < 2; n++) {
        const char* from = buffer + (2 * l + n < P ? 2 * l + n : 0) * INT8_ROW;
        right_scales[n] = *(const uint2*)(from + 2 * DIM + 8);
        left_scales[n] = (u32) * (const u16*)(from + 2 * DIM + 2 * blockIdx.x) << 16;
        UNROLL for (int i = 0; i < 4; i++) left[n][i] = *(const signed char*)(from + lines + g + 8 * i);
        UNROLL for (int h = 0; h < 2; h++) load(right[n][h], from + DIM + 64 * h + 16 * (g >> 1));
    }

    const Weights<P> weights(total);
    float left_scale[2], right_scale[2][2];
    const u32 upper_group = g & 4 ? 0x3244 : 0x1044;  // picks the scale of the upper 32 columns of 64, or the lower
    UNROLL for (int n = 0; n < 2; n++) {
        const float weight = weights.of(2 * l + n);
        // `right` in units of a power of two above its largest scale, which goes to `left`.
        const uint2 s = weight > 0 ? right_scales[n] : make_uint2(0, 0);  // without a token, anything may be there
        const float r = larger(real(s.x << 16), real(s.x & 0xffff0000), real(s.y << 16), real(s.y & 0xffff0000));
        const float inverse = weight > 0 ? inverse_power_above(fmaxf(r, 1e-30f)) : 0.f;
        left_scale[n] = weight > 0 ? real(left_scales[n]) * weight * reciprocal(inverse) : 0.f;
        right_scale[n][0] = real(bytes(s.x, 0, upper_group)) * inverse * (LARGEST_FACTOR / BYTE);
        right_scale[n][1] = real(bytes(s.y, 0, upper_group)) * inverse * (LARGEST_FACTOR / BYTE);
    }

    // Everything in units in which no term is above 1 / 4.
    const u32 upper_half = l & 2 ? 0x3244 : 0x1044;
    float largest = fmaxf(left_scale[0], left_scale[1]) * 128, old_scale[4][2];
    UNROLL for (int i = 0; i < 4; i++) {
        old_scale[i][0] = real(bytes(old_scales[i].x, 0, upper_half)) * weights.stored;
        old_scale[i][1] = real(bytes(old_scales[i].y, 0, upper_half)) * weights.stored;
        largest = fmaxf(largest, fmaxf(old_scale[i][0], old_scale[i][1]));
    }
    largest = real(__reduce_max_sync(ALL, bits(fmaxf(largest, 1e-30f))));
    const float to_unit = inverse_power_above(largest) * (LARGEST_FACTOR / BYTE), unit = reciprocal(to_unit);

    const Unpack unpack;
    const u32 pick = g & 1 ? 0x6622 : 0x4400;
    u32 a[4], b[2][8];
    UNROLL for (int i = 0; i < 4; i++)
        a[i] = to_f16((float)left[0][i] * (left_scale[0] * to_unit * (BYTE / LARGEST_FACTOR)),
                      (float)left[1][i] * (left_scale[1] * to_unit * (BYTE / LARGEST_FACTOR)));
    UNROLL for (int h = 0; h < 2; h++) {
        const Scale scale(right_scale[0][h], right_scale[1][h]);
        UNROLL for (int k = 0; k < 4; k++) {
            const u32 x = right[0][h][k], y = right[1][h][k];
            b[h][2 * k] = scale(unpack.even(bytes(x, y, pick)));
            b[h][2 * k + 1] = scale(unpack.even(bytes(x, y, pick + 0x1111)));
        }
    }

    Random random = {pool.seed ^ (blockIdx.z * 0x85ebca6b + blockIdx.y * 0xc2b2ae35 + lines * 32 + t) * 0x27d4eb2f};
    u32 noise[4] = {random.next()}, more_noise = random.next();
    UNROLL for (int k = 1; k < 4; k++) noise[k] = noise[k - 1], step(noise[k], FACTOR_A);
    UNROLL for (int i = 0; i < 4; i += 2) {
        u32 new_scales[2][2];
        UNROLL for (int h = 0; h < 2; h++) {
            u32 c[2][8], most[2];
            const u32 old = round_factors(old_scale[i][h] * to_unit * BYTE, old_scale[i + 1][h] * to_unit * BYTE,
                                          random.next());
            const Scale scale0(bytes(old, 0, 0x1010)), scale1(bytes(old, 0, 0x3232));
            UNROLL for (int k = 0; k < 4; k++) {
                c[0][2 * k] = scale0(unpack.even(state[i][h][k])), c[0][2 * k + 1] = scale0(unpack.odd(state[i][h][k]));
                c[1][2 * k] = scale1(unpack.even(state[i + 1][h][k]));
                c[1][2 * k + 1] = scale1(unpack.odd(state[i + 1][h][k]));
            }
            UNROLL for (int k = 0; k < 8; k++) mma_f16(c[0][k], c[1][k], a[i], a[i + 1], b[h][k]);
            UNROLL for (int n = 0; n < 2; n++) {
                most[n] = larger_f16(larger_f16(larger_f16(c[n][0], c[n][1]), larger_f16(c[n][2], c[n][3])),
                                     larger_f16(larger_f16(c[n][4], c[n][5]), larger_f16(c[n][6], c[n][7])));
            }
            u32 both = larger_f16(bytes(most[0], most[1], 0x5410), bytes(most[0], most[1], 0x7632));
            both = larger_f16(both, __shfl_sync(ALL, both, t ^ 1));
            u32 more[4];
            UNROLL for (int k = 0; k < 4; k++) more[k] = step(more_noise, FACTOR_B);
            const float to[2] = {scale_for(low_f16(both) * unit), scale_for(high_f16(both) * unit)};
            const u32 by = round_factors(unit * STEP * reciprocal(to[0]), unit * STEP * reciprocal(to[1]),
                                         random.next());
            UNROLL for (int n = 0; n < 2; n++) {
                const u32 factors = bytes(by, 0, n ? 0x3232 : 0x1010);
                new_scales[n][h] = bits(to[n]);
                u32 made[4];
                UNROLL for (int k = 0; k < 4; k++)
                    made[k] = bytes(round_f16(c[n][2 * k], factors, noise[2 * n], more[k]),
                                    round_f16(c[n][2 * k + 1], factors, noise[2 * n + 1], more[k]), 0x6240);
                store(line[i + n] + 64 * h, made);
            }
        }
        UNROLL for (int n = 0; n < 2; n++) {
            const u32 mine = bytes(new_scales[n][0], new_scales[n][1], 0x7632);  // of columns 32 (l / 2) and + 64
            const u32 others = __shfl_sync(ALL, mine, t ^ 2);
            if (l == 0)
                *(uint2*)line_scales[i + n] = make_uint2(bytes(mine, others, 0x5410), bytes(mine, others, 0x7632));
        }
    }
}

#define ARGUMENTS                                                                                                   \
    char *rows, const float *totals, const int *slots, const int64_t *states, const int64_t *first_rows,            \
        const int64_t *buffer_rows, const int64_t *strongest_rows, int slot_rows, int heads, u32 seed
#define POOL                                                                                                        \
    { rows, totals, slots, states, first_rows, buffer_rows, strongest_rows, slot_rows, heads, seed }

// Fewer registers let more warps run at a time; these limits were the fastest of 64, 72, 80, 88, 96, 104 and 128.
extern "C" __global__ __maxnreg__(96) void low_rank_bf16(ARGUMENTS) { fold_low_rank<RANK, PERIOD>(POOL); }
extern "C" __global__ __maxnreg__(80) void low_rank_int8(ARGUMENTS) { fold_low_rank_int8<RANK, PERIOD>(POOL); }
extern "C" __global__ void dense_bf16(ARGUMENTS) { fold_dense<PERIOD>(POOL); }
extern "C" __global__ void dense_int8(ARGUMENTS) { fold_dense_int8<PERIOD>(POOL); }
