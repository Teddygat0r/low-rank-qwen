// The write-back of KDA states of full size in int8, in the format of `full_layout.h`. A block of four warps has one
// state: it puts `(stored + sum_n left_n right_n^T) D` together in shared memory, finds its strongest directions and
// stores it.
//
// The directions change little in 8 tokens. So the search starts from the old ones and takes two rounds; it loses no
// more than three rounds from random ones. Some noise next to them lets a state start from nothing.
//
// Compiled with -DKDA=1. The buffer has 8 rows, of which `fold_kda.cu` describes the format.
#include "full.h"

static_assert(KDA && PERIOD == 8);
constexpr int TOKEN_ROW = 400, TOKEN_RIGHT = DIM + 16;  // bytes: `write`, its 4 scales, 8 unused ones, `key / D`
constexpr int ROUNDS = 2;
constexpr float NOISE_AT_START = 0.02f;                 // next to 1, the largest number of a direction

struct alignas(16) Shared {
    Space<DIRECTIONS> cut;
    float decay[DIM], by_key[DIM];
    float strongest[WARPS][DIRECTIONS];
};

// The largest `x` of a group of 4 threads.
FN float largest_of_group(float x) {
    x = fmaxf(x, __shfl_xor_sync(ALL, x, 1));
    return fmaxf(x, __shfl_xor_sync(ALL, x, 2));
}

FN float upper_half(u32 x) { return real(x & 0xffff0000); }

FN void fold(const Pool& pool, const float* probe) {
    __shared__ Shared sm;
    const int t = threadIdx.x, warp = t >> 5, g = t >> 2 & 7, l = t & 3;
    const int member = blockIdx.y, slot = pool.slots[blockIdx.x];
    char* rows = pool.rows + (int64_t)slot * pool.slot_rows * INT8_ROW;
    const Pieces state = {rows + pool.first_rows[member] * INT8_ROW, rows + pool.strongest_rows[member] * INT8_ROW};
    const char* buffer = rows + pool.buffer_rows[member] * INT8_ROW;
    const Channels channels(pool, member, slot);
    Random random = {pool.seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + t) * 0x27d4eb2f};

    // All reads first, so that they wait for memory together. A warp has 32 lines, in two halves of 16; a thread has
    // lines g and g + 8 of each and the channels 16 l to 16 l + 15 of every 64. For the tensor cores it also has
    // `right` of tokens 2 l and 2 l + 1, and of directions 2 l and 2 l + 1, at the channels of its group.
    u32 numbers[4][2][4], by_line[4], keys[2][16], rights[2][16];
    float token_left[4][2], left[4][2];
    auto line_of = [&](int i) { return 32 * warp + 8 * i + g; };
    UNROLL for (int i = 0; i < 4; i++) {
        by_line[i] = *(const u16*)state.at(BY_LINE + 2 * line_of(i));
        UNROLL for (int h = 0; h < 2; h++) load(numbers[i][h], state.first + part_at(line_of(i), l + 4 * h));
    }
    const u32 raw_by_key = *(const u16*)state.at(BY_KEY + 2 * t), start = *(const u32*)state.at(SHIFT);
    const float own_decay = channels.decay[t];
    float begin[DIRECTIONS];
    UNROLL for (int n = 0; n < DIRECTIONS; n++)
        begin[n] = real(*(const u16*)state.at(LEFTS + 2 * DIM * n + 2 * t) << 16);
    UNROLL for (int n = 0; n < 2; n++) {
        const char* from = buffer + (2 * l + n) * TOKEN_ROW;
        const u32 here = channels.tokens >> (2 * l + n) & 1 ? ~0u : 0u;  // if not, anything may be there
        const float scale = real((u32) * (const u16*)(from + DIM + 2 * warp) << 16 & here);
        UNROLL for (int i = 0; i < 4; i++)
            token_left[i][n] = here ? (float)*(const signed char*)(from + line_of(i)) * scale : 0;
        UNROLL for (int k = 0; k < 16; k += 4) {
            const int column = 128 * (k >> 3) + 4 * (k & 7) + 32 * (g >> 1);  // in bytes
            load(&keys[n][k], from + TOKEN_RIGHT + column);
            UNROLL for (int i = 0; i < 4; i++) keys[n][k + i] &= here;
            if (l < 2) load(&rights[n][k], state.at(RIGHTS + 2 * DIM * (2 * l + n)) + column);
            else UNROLL for (int i = 0; i < 4; i++) rights[n][k + i] = 0;
        }
        UNROLL for (int i = 0; i < 4; i++)
            left[i][n] =
                l < 2 ? real(*(const u16*)state.at(LEFTS + 2 * DIM * (2 * l + n) + 2 * line_of(i)) << 16) : 0.f;
    }

    sm.decay[t] = own_decay, sm.by_key[t] = real(raw_by_key << 16) * own_decay;
    UNROLL for (int n = 0; n < DIRECTIONS; n++) {
        const float most = real(__reduce_max_sync(ALL, bits(fabsf(begin[n]))));
        if ((t & 31) == n) sm.strongest[warp][n] = most;
    }
    __syncthreads();
    UNROLL for (int n = 0; n < DIRECTIONS; n++) {
        const float most = larger(sm.strongest[0][n], sm.strongest[1][n], sm.strongest[2][n], sm.strongest[3][n]);
        number(sm.cut.left, n, t) =
            begin[n] * reciprocal(fmaxf(most, 1e-30f)) + NOISE_AT_START * probe[t * DIRECTIONS + n];
    }

    float largest = 0;
    UNROLL for (int half = 0; half < 2; half++) {
        // `write` as a sum of two bfloat16 numbers. The directions are exact in one.
        u32 a[4], b[2];
        UNROLL for (int s = 0; s < 2; s++) {
            const float *x = token_left[2 * half + s], *y = left[2 * half + s];
            const float upper0 = upper_half(bits(x[0])), upper1 = upper_half(bits(x[1]));
            a[s] = bytes(bits(upper0), bits(upper1), 0x7632);
            a[2 + s] = bytes(bits(x[0] - upper0) + 0x8000, bits(x[1] - upper1) + 0x8000, 0x7632);
            b[s] = bytes(bits(y[0]), bits(y[1]), 0x7632);
        }
        float made[2][32];
        UNROLL for (int k = 0; k < 16; k++) {
            const u32 pick = g & 1 ? 0x7632 : 0x5410;
            const u32 key = bytes(keys[0][k], keys[1][k], pick), right = bytes(rights[0][k], rights[1][k], pick);
            float c[4] = {0, 0, 0, 0};
            mma_bf16(c, a[0], a[1], a[2], a[3], key, key);
            mma_bf16(c, b[0], b[1], 0, 0, right, 0);
            UNROLL for (int s = 0; s < 2; s++) made[s][2 * k] = c[2 * s], made[s][2 * k + 1] = c[2 * s + 1];
        }
        float most[2] = {0, 0};
        UNROLL for (int h = 0; h < 2; h++)
            UNROLL for (int k = 0; k < 16; k += 4) {
                const int column = 64 * h + 16 * l + k;
                const float4 decay = *(const float4*)&sm.decay[column], by_key = *(const float4*)&sm.by_key[column];
                const float d[4] = {decay.x, decay.y, decay.z, decay.w};
                const float scale[4] = {by_key.x, by_key.y, by_key.z, by_key.w};
                UNROLL for (int s = 0; s < 2; s++) {
                    const int i = 2 * half + s;
                    const int word = (int)numbers[i][h][k >> 2];
                    const float n[4] = {(float)(signed char)word, (float)(signed char)(word >> 8),
                                        (float)(signed char)(word >> 16), (float)(word >> 24)};
                    float* x = &made[s][16 * h + k];
                    UNROLL for (int j = 0; j < 4; j++) {
                        const float stored = (n[j] - shift_of(start, column + j)) * real(by_line[i] << 16);
                        x[j] = fmaf(x[j], d[j], stored * scale[j]);
                    }
                    most[s] = fmaxf(most[s], larger(x[0], x[1], x[2], x[3]));
                }
            }
        UNROLL for (int s = 0; s < 2; s++) {
            const int line = line_of(2 * half + s);
            const float of_line = fmaxf(largest_of_group(most[s]), 1e-30f), to_line = inverse_power_above(of_line);
            largest = fmaxf(largest, of_line);
            if (l == 0) sm.cut.scale[line] = 1 / to_line;
            UNROLL for (int k = 0; k < 32; k += 4) {
                const float* x = &made[s][k];
                // At random: f16 would undo a slow decay of a state whose rest is much smaller than its directions.
                const u32 low = random.next(), high = random.next();
                sm.cut.state[line][chunk_at(line, (k >> 4) * 16 + 4 * l + (k >> 2 & 3))] = {
                    round_factors(x[0] * to_line, x[1] * to_line, low),
                    round_factors(x[2] * to_line, x[3] * to_line, high)};
            }
        }
    }
    const float of_warp = real(__reduce_max_sync(ALL, bits(largest)));
    if ((t & 31) == 0) sm.cut.largest[warp] = of_warp;
    __syncthreads();
    // The same bits for the whole block.
    Random common = {pool.seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + 128) * 0x27d4eb2f};
    store_full(sm.cut, state, ROUNDS, common.next());
}

// With 128 registers a core has four blocks at once. With fewer it has five, but they move so much out of registers and
// back that it takes longer.
extern "C" __global__ __maxnreg__(128) void dense(ARGUMENTS, const float* probe) { fold(POOL, probe); }
