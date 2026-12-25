// The rows of a `DelayedStore` as the write-backs see them, for `fold.cu` and `fold16.cu`.
#pragma once
#include "warp.h"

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

// `x &= mask` in assembly, so that the compiler leaves it in its branch.
FN void keep(u32& x, u32 mask) { asm volatile("and.b32 %0, %0, %1;" : "+r"(x) : "r"(mask)); }

#define ARGUMENTS                                                                                                   \
    char *rows, const float *totals, const int *slots, const int64_t *states, const int64_t *first_rows,            \
        const int64_t *buffer_rows, const int64_t *strongest_rows, int slot_rows, int heads, u32 seed
#define POOL                                                                                                        \
    { rows, totals, slots, states, first_rows, buffer_rows, strongest_rows, slot_rows, heads, seed }
