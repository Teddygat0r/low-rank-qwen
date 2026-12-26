// The rows of a `DelayedStore` as the write-backs see them, for `fold.cu` and `fold16.cu`.
#pragma once
#include "warp.h"

constexpr int DIM = 128;                      // numbers in `left` and in `right`
constexpr int ROW = 2 * DIM * 2;              // bytes of a row in bfloat16
constexpr int INT8_ROW = 2 * DIM + 16;        // in int8: the numbers, then a bfloat16 scale for every 32 of them

#ifndef KDA
#define KDA 0  // 1 for the states of `sglang_kda.store`, in bfloat16
#endif

// The tables of `DelayedStore`, one entry per state of a size, and the slots to fold.
struct Pool {
    char* rows;
    const float* totals;
    const int* slots;
    const int64_t *states, *first_rows, *buffer_rows, *strongest_rows;
    int slot_rows, heads;
    u32 seed;
#if KDA
    // `totals` are the products `D` of the gates, 128 per state and in two copies, and `states` counts in them.
    const u32* marks;            // per layer and slot: a bit for every token in the buffer, and in bit 16 the current copy
    const int64_t* layer_marks;  // where those of a state's layer begin
    int pool_slots;
#endif
};

#if KDA
// What a write-back needs to know about a state: which rows of its buffer exist, and `D`, by which `right` is multiplied.
struct Channels {
    u32 tokens;
    const float* decay;
    FN Channels(const Pool& pool, int member, int slot) {
        const u32 marks = pool.marks[pool.layer_marks[member] + slot];
        tokens = marks & 0xffff;
        const int64_t copy = marks >> 16 & 1;
        decay = pool.totals + (pool.states[member] + (copy * pool.pool_slots + slot) * pool.heads) * DIM;
    }
};

// `D` for the columns `first` to `first + 7`.
FN void load_decay(float* to, const float* decay, int first) {
    const float4 x = *(const float4*)(decay + first), y = *(const float4*)(decay + first + 4);
    to[0] = x.x, to[1] = x.y, to[2] = x.z, to[3] = x.w, to[4] = y.x, to[5] = y.y, to[6] = y.z, to[7] = y.w;
}

// Two bfloat16 numbers times those of `D`.
FN u32 decayed(u32 x, const float* decay) {
    return bytes(bits(real(x << 16) * decay[0]) + 0x8000, bits(real(x & 0xffff0000) * decay[1]) + 0x8000, 0x7632);
}

// The factors that bring a row of `right` to length 1, and back for `left`, given its `square`. 0 for a row that is
// empty or forgotten (`NEGLIGIBLE_LENGTH`). A row that is not `used`, a copy of row 0, gets no weight on the left.
FN void unit_length(float square, bool used, float& length, float& inverse) {
    inverse = square > 1e-24f ? reciprocal_root(square) : 0.f;
    length = used ? square * inverse : 0.f;
}
#endif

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
        const int64_t *buffer_rows, const int64_t *strongest_rows, int slot_rows, int heads, u32 seed MORE_ARGUMENTS
#define POOL                                                                                                        \
    { rows, totals, slots, states, first_rows, buffer_rows, strongest_rows, slot_rows, heads, seed MORE_POOL }
#if KDA
#define RIGHT_WEIGHT(row) sm.inverse[row]
#define MORE_ARGUMENTS , const u32 *marks, const int64_t *layer_marks, int pool_slots
#define MORE_POOL , marks, layer_marks, pool_slots
#else
#define RIGHT_WEIGHT(row) 1.f
#define MORE_ARGUMENTS
#define MORE_POOL
#endif
