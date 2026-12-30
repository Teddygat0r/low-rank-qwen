// What `decode.cu` (one token) and `check.cu` (several guessed ones) share: where the states of a layer are, fetching
// and multiplying their rows, and writing new ones. `delayed.py` describes the layout of the pool.
//
// Compiled with -DINT8=0/1 -DPERIOD=4/8 -DHEADS -DKEY_HEADS -DBIAS_BF16=0/1, with -DRANK_16=1 for layers with states of
// rank 16, so that the others do not pay for them, and with -DTOKENS for several tokens per request.
//
// With -DKDA=1 for the states of `sglang_kda.store`, for one token. Their gates have one number per key coordinate, which
// moves from the rows to the query and the key (`gate_channels` in `decode.cu`); after that all rows count the same. In
// int8 their buffers have rows of another kind (`MIXED`), and states of full size the format of `full_layout.h`.
#pragma once
#include <cuda/ptx>
#include <cstdint>

#include "full_layout.h"

namespace ptx = cuda::ptx;

#ifndef TOKENS
#define TOKENS 1
#endif
#ifndef KDA
#define KDA 0
#endif
static_assert(!(KDA && TOKENS > 1));
#define MIXED (KDA && INT8)  // the rows of a buffer are `write` in int8 and `key / D` in bfloat16, whose range int8 lacks

constexpr int T = TOKENS;                    // per request in one launch
constexpr int DIM = 128;                     // of keys and values
constexpr int NUMBERS = (2 * KEY_HEADS + HEADS) * DIM;  // of a token: queries of all key heads, their keys, all values
constexpr int KEPT = PERIOD > T ? PERIOD - T : 1;       // the most tokens that a buffer holds before a launch
constexpr int WARPS = 4;                     // per group
constexpr int GROUPS = INT8 ? 4 : 1;         // of numbers with a scale of their own, in half a row
constexpr int ROW = INT8 ? 272 : 512;        // bytes of a row of the pool: `left | right`, in int8 with 8 scales behind
constexpr int HALF = INT8 ? DIM : 2 * DIM;   // bytes of `left`, of `right`, and of a line of a full-size state
constexpr int SCALES = 2 * DIM;              // where the scales start in a row (int8)
constexpr int TOKEN_ROW = MIXED ? 400 : ROW;  // bytes of a row of the buffer; if mixed: `write`, its 4 scales, 8 unused
                                              // bytes so that 16 can be loaded at once, and `key / D`
constexpr int TOKEN_SCALES = MIXED ? DIM : SCALES, TOKEN_RIGHT = MIXED ? DIM + 16 : HALF;
constexpr int BUFFER_ROWS = MIXED ? PERIOD * 3 / 2 : PERIOD;  // how many rows of the pool a buffer takes
constexpr int MAX_RANK = 8;                  // of a state on one warp
constexpr int FULL_BYTES = INT8 ? DIM / 2 * ROW : DIM * HALF;
constexpr float EMPTY = __builtin_huge_valf();

struct Member {
    uint32_t first_row;  // of the state, in slot 0
    int head, rank;
#if MIXED
    uint32_t second_row;  // of the strongest direction, or the second piece of a full-size state
#endif
};

struct Layer {
    uint32_t slot_rows, buffer_row, strongest_row;  // rows per slot; where the buffers and strongest directions begin
    int full, middle, low;  // how many heads have states of full size, of rank 16 and smaller ones, in this order in
                            // `members`
#if KDA
    int64_t next_copy;  // from one copy of the products of gates to the other, in numbers
#endif
    Member members[HEADS];
};

// Query and key, each cut into two parts that the tensor cores can take: planes 0-1 and 2-3 (see `cut`).
template <bool BYTES> struct ProbeFor {
    alignas(16) uint32_t planes[4][BYTES ? 32 : 64];
};
using Probe = ProbeFor<INT8>;

// ---- small things ----

__device__ __forceinline__ float low_bf16(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float high_bf16(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }

struct Four {
    float x[4];
    __device__ __forceinline__ Four(uint2 bits)
        : x{low_bf16(bits.x), high_bf16(bits.x), low_bf16(bits.y), high_bf16(bits.y)} {}
    __device__ __forceinline__ float operator[](int i) const { return x[i]; }
    __device__ __forceinline__ float& operator[](int i) { return x[i]; }
};

__device__ __forceinline__ uint32_t to_bf16x2(float low, float high) {
    uint32_t result;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(high), "f"(low));
    return result;
}

// Byte `selector & 7` of `x` as a signed number. Left alone, the compiler converts bytes in a unit 4 times slower.
template <int selector> __device__ __forceinline__ float signed_byte(uint32_t x) {
    int result;
    asm("prmt.b32 %0, %1, %1, %2;" : "=r"(result) : "r"(x), "n"(0x8880 + 0x1111 * selector));
    return result;
}

// `x`, which is the same in all threads of a warp. The compiler only believes it of a vote; without that it makes sure at
// every shuffle behind a branch on `x` that the threads are still together.
__device__ __forceinline__ bool same(bool x) { return __any_sync(0xffffffffu, x); }

template <class T> __device__ __forceinline__ T load(const void* p) { return *static_cast<const T*>(p); }

// `BYTES * count` bytes behind `base`: one instruction, where an index of 64 bits takes up to six.
template <uint32_t BYTES> __device__ __forceinline__ const char* ahead(const void* base, uint32_t count) {
    return static_cast<const char*>(base) + uint64_t(count) * BYTES;
}
template <uint32_t BYTES> __device__ __forceinline__ char* ahead(void* base, uint32_t count) {
    return static_cast<char*>(base) + uint64_t(count) * BYTES;
}

// The GPU's own functions, good to about 22 bits.
#define GPU_FUNCTION(name, instruction)                    \
    __device__ __forceinline__ float name(float x) {       \
        asm(instruction ".approx.ftz.f32 %0, %0;" : "+f"(x)); \
        return x;                                          \
    }
GPU_FUNCTION(power_of_2, "ex2")
GPU_FUNCTION(log_2, "lg2")
GPU_FUNCTION(inverse, "rcp")
GPU_FUNCTION(inverse_root, "rsqrt")
__device__ __forceinline__ float fast_exp(float x) { return power_of_2(x * 1.44269504f); }
__device__ __forceinline__ float fast_log(float x) { return log_2(x) * 0.693147181f; }

// The sum or the largest `x` of 2^(5 - FROM) threads.
template <int FROM = 0> __device__ __forceinline__ float sum(float x) {
    for (int bit = FROM; bit < 5; bit++) x += __shfl_xor_sync(0xffffffffu, x, 1 << bit);
    return x;
}

// The largest `x` of 2^TO threads, for numbers that are not negative: in a whole warp their bits are compared at once.
template <int TO = 5> __device__ __forceinline__ float largest(float x) {
    if constexpr (TO == 5) {
        return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(x)));
    } else {
        for (int bit = 0; bit < TO; bit++) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1 << bit));
        return x;
    }
}

__device__ __forceinline__ void fetch(uint64_t* arrived, void* to, const void* from, uint32_t bytes) {
    // The state is not read again before the next token, so the cache may drop it first.
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(uint32_t(__cvta_generic_to_shared(to))), "l"(from), "r"(bytes),
                 "r"(uint32_t(__cvta_generic_to_shared(arrived))), "l"(policy) : "memory");
}

#if MIXED
// A state of full size without its scales per channel, which a warp needs earlier, and its tokens.
__device__ __forceinline__ void fetch_full(uint64_t* arrived, char* stored, const char* first, const char* second,
                                           char* buffer, const char* tokens, int filled) {
    ptx::mbarrier_init(arrived, 1);
    ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, arrived,
                                   BY_KEY + filled * TOKEN_ROW);
    fetch(arrived, stored, first, FIRST_PIECE);
    fetch(arrived, stored + FIRST_PIECE, second, BY_KEY - FIRST_PIECE);
    if (filled) fetch(arrived, buffer, tokens, filled * TOKEN_ROW);
}
#endif

// The rows of a state: `stored_bytes` at `state`, and its tokens.
__device__ __forceinline__ void fetch_rows(uint64_t* arrived, char* stored, const char* state, uint32_t stored_bytes,
                                           char* buffer, const char* tokens, int filled) {
    ptx::mbarrier_init(arrived, 1);
    ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, arrived,
                                   stored_bytes + filled * TOKEN_ROW);
    fetch(arrived, stored, state, stored_bytes);
    if (filled) fetch(arrived, buffer, tokens, filled * TOKEN_ROW);
}

__device__ __forceinline__ void wait(uint64_t* arrived) {
    while (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_cta, arrived, 0)) {}
}

// ---- rows times query and key on the tensor cores ----

// A product takes 16 rows and 8 columns, of which columns 0-3 hold the parts of query and key. It leaves the results of
// rows `lane / 4` and `lane / 4 + 8` with the query in the threads with `lane % 4 == 0` and with the key where it is 1.

// The largest number with two signed digits to the base 256. 16 bits suffice: query and key come in bfloat16.
constexpr float FIXED = 32639;

// Cut this thread's 4 numbers, all at most `1 / per_unit` (int8), into the two parts.
template <bool BYTES>
__device__ __forceinline__ void cut(ProbeFor<BYTES>& probe, int plane, int lane, const float* x, float per_unit) {
    if constexpr (BYTES) {
        // The sum has x * FIXED + 128 in its last 16 bits: the upper digit, and the lower one with its sign flipped.
        uint32_t digits[4];
        for (int i = 0; i < 4; i++) digits[i] = __float_as_uint(fmaf(x[i], per_unit, 12582912.f + 128.f));
        const uint32_t a = __byte_perm(digits[0], digits[1], 0x5140), b = __byte_perm(digits[2], digits[3], 0x5140);
        const int place = (lane & 3) * 8 + (lane >> 2);  // the 8 words of a thread in a product lie together
        probe.planes[plane][place] = __byte_perm(a, b, 0x5410) ^ 0x80808080u;
        probe.planes[plane + 1][place] = __byte_perm(a, b, 0x7632);
    } else {  // rounded to bfloat16, and what the rounding left over
        const uint2 rough = {to_bf16x2(x[0], x[1]), to_bf16x2(x[2], x[3])};
        const Four r(rough);
        reinterpret_cast<uint2*>(probe.planes[plane])[lane] = rough;
        reinterpret_cast<uint2*>(probe.planes[plane + 1])[lane] = {to_bf16x2(x[0] - r[0], x[1] - r[1]),
                                                                  to_bf16x2(x[2] - r[2], x[3] - r[3])};
    }
}

template <bool BYTES> struct PartsFor {
    uint32_t words[BYTES ? 8 : 16];

    __device__ __forceinline__ PartsFor(const ProbeFor<BYTES>& probe, int lane) {
        const bool used = lane < 16;
        const uint32_t* plane = probe.planes[(lane >> 2) & 3];
        for (int i = 0; i < (BYTES ? 2 : 4); i++) {
            const uint4 x = load<uint4>(BYTES ? plane + (lane & 3) * 8 + 4 * i : plane + 16 * i + (lane & 3) * 4);
            words[4 * i] = used ? x.x : 0, words[4 * i + 1] = used ? x.y : 0;
            words[4 * i + 2] = used ? x.z : 0, words[4 * i + 3] = used ? x.w : 0;
        }
    }
};
using Parts = PartsFor<INT8>;

__device__ __forceinline__ void multiply(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Rows `rows_a + i * ROW` and `rows_b + i * ROW` (i < 8, and i <= last_b) of int8 times the numbers that the parts
// of query and key stand for. `scales_*` are those of this thread's two rows.
template <bool BYTES>
__device__ __forceinline__ float2 products_int8(const PartsFor<BYTES>& parts, int lane, const char* rows_a, const char* rows_b,
                                                uint2 scales_a, uint2 scales_b, int last_b = 7) {
    // `ldmatrix` hands every thread its part of 4 blocks of 8 rows x 16 columns; each thread names one row of a block.
    const char* row = (lane & 8 ? rows_b + min(lane & 7, last_b) * ROW : rows_a + (lane & 7) * ROW) + (lane & 16);
    const Four scale_a(scales_a), scale_b(scales_b);
    float2 total = {0, 0};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t a[4];
        int c[4];
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
            : "r"(uint32_t(__cvta_generic_to_shared(row + 32 * i)))
            : "memory");
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
            : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(parts.words[2 * i]), "r"(parts.words[2 * i + 1]), "r"(0));
        total.x = fmaf(float(c[0] + c[1] * 256), scale_a[i], total.x);
        total.y = fmaf(float(c[2] + c[3] * 256), scale_b[i], total.y);
    }
    return total;
}

// The same in bfloat16, for two rows named by the thread. Of every 32 bytes x 4 that a quad reads per row, each of its
// threads takes 16 that lie together; the order of the columns does not matter to a product.
template <bool BYTES>
__device__ __forceinline__ float2 products_bf16(const PartsFor<BYTES>& parts, int lane, const char* a, const char* b) {
    float c[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint4 x = load<uint4>(a + 64 * i + 16 * (lane & 3)), y = load<uint4>(b + 64 * i + 16 * (lane & 3));
        multiply(c, {x.x, y.x, x.y, y.y}, parts.words[4 * i], parts.words[4 * i + 1]);
        multiply(c, {x.z, y.z, x.w, y.w}, parts.words[4 * i + 2], parts.words[4 * i + 3]);
    }
    return {c[0] + c[1], c[2] + c[3]};
}

#if MIXED
// 16 lines of a full-size state, the first a multiple of 16, times the numbers that the parts of query and key stand
// for.
__device__ __forceinline__ float2 products_lines(const Parts& parts, int lane, const char* numbers, int first) {
    const int line = first + (lane & 15);
    int c[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t a[4];
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
            : "r"(uint32_t(__cvta_generic_to_shared(numbers + part_at(line, 2 * i + (lane >> 4)))))
            : "memory");
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(parts.words[2 * i]), "r"(parts.words[2 * i + 1]));
    }
    return {float(c[0] + c[1] * 256), float(c[2] + c[3] * 256)};
}
#endif

// ---- a new row ----

// Numbers that share a scale, `N` of them in this thread and 32 in all, rounded at random but right on average. They end
// up in the last byte of `numbers`.
template <int N> __device__ __forceinline__ uint32_t pack(const float* x, uint32_t (&numbers)[N]) {
    float most = 0;
    for (int i = 0; i < N; i++) most = fmaxf(most, fabsf(x[i]));
    most = largest<N == 4 ? 3 : N == 2 ? 4 : 5>(most);
    const uint32_t scale = to_bf16x2(fmaxf(most * (1 / 126.5f), 1e-30f), 0);
    const float per_step = inverse(low_bf16(scale));
    for (int i = 0; i < N; i++) {
        const uint32_t hash = __float_as_uint(x[i]) * 2654435769u;               // 2^32 / golden ratio
        const float noise = __uint_as_float(__funnelshift_rc(hash, 0x7f, 9));    // 1 to 2
        // Rounds down: the last sum is rounded to a whole number, which is then in its last bits.
        numbers[i] = __float_as_uint(fmaf(x[i], per_step, noise) - 1.5f + 12582912.f);
    }
    return scale;
}

// Store half a row of a buffer, 4 numbers per thread.
__device__ __forceinline__ void store_half(char* row, int half, int lane, const float* x) {
    if (INT8 && !(MIXED && half)) {
        uint32_t n[4];
        const uint32_t scale = pack<4>(x, n);
        reinterpret_cast<uint32_t*>(row + half * HALF)[lane] =
            __byte_perm(__byte_perm(n[0], n[1], 0x0040), __byte_perm(n[2], n[3], 0x0040), 0x5410);
        if ((lane & 7) == 0) reinterpret_cast<uint16_t*>(row + TOKEN_SCALES + half * 8)[lane >> 3] = scale;
    } else {
        reinterpret_cast<uint2*>(row + half * TOKEN_RIGHT)[lane] = {to_bf16x2(x[0], x[1]), to_bf16x2(x[2], x[3])};
    }
}

// ---- what a token brings ----

#if BIAS_BF16
typedef uint16_t Bias;
__device__ __forceinline__ float bias(Bias x) { return low_bf16(x); }
#else
typedef float Bias;
__device__ __forceinline__ float bias(Bias x) { return x; }
#endif

struct Inputs {
    const uint16_t *__restrict__ mixed, *__restrict__ a, *__restrict__ b;
    const float* __restrict__ A_log;
    const Bias* __restrict__ dt_bias;
    const int *__restrict__ slots, *__restrict__ position;  // how full the buffers are: one number for one token, else one
                                                            // per slot
    int requests;
    float query_scale;
#if KDA
    const uint32_t* __restrict__ marks;  // per slot: a bit per token in the buffer; bit 16: the current copy
    float gate_bound, least_log_gate;    // 0 stands for no bound
#endif
};

// Decay and write strength. Also stores the token's entry of `totals`, given the total `before` it.
struct Decay {
    float logarithm, decay, beta;
};

// What it is made of. To load it is a step of its own, so that a warp can ask main memory for all it needs before it
// calculates.
#if KDA
struct RawDecay {
    uint32_t b;
};

__device__ __forceinline__ RawDecay load_raw_decay(const Inputs& in, int request, int head) {
    return {in.b[request * HEADS + head]};
}

__device__ __forceinline__ Decay decay_of(const RawDecay& raw) {  // see `gate_channels` for the decays
    return {0, 1, inverse(1 + fast_exp(-low_bf16(raw.b)))};
}
#else
struct RawDecay {
    uint32_t a, b;
    float bias, speed;
};

__device__ __forceinline__ RawDecay load_raw_decay(const Inputs& in, int request, int head) {
    const uint32_t i = request * HEADS + head;
    return {in.a[i], in.b[i], bias(in.dt_bias[uint32_t(head)]), in.A_log[uint32_t(head)]};
}

__device__ __forceinline__ Decay decay_of(const RawDecay& raw) {
    const float x = low_bf16(raw.a) + raw.bias, strength = low_bf16(raw.b);
    const float softplus = x <= 20 ? fast_log(1 + fast_exp(x)) : x;
    const float logarithm = -fast_exp(raw.speed) * softplus;
    return {logarithm, fast_exp(logarithm), inverse(1 + fast_exp(-strength))};
}
#endif

__device__ __forceinline__ Decay load_decay(const Inputs& in, int request, int head) {
    return decay_of(load_raw_decay(in, request, head));
}

// The smallest of the totals of the tokens so far, of which this thread has `total`. They only fall.
__device__ __forceinline__ float total_before(float total) { return -largest(fmaxf(-total, 0.f)); }

struct Pool {
    char* __restrict__ rows;
    float* __restrict__ totals;
};

// A state, and the first of its new tokens. The others follow, `HEADS` or `NUMBERS` further on.
struct Place {
    int request, head, rank, slot, filled;
    uint32_t line;  // the first of the token's `NUMBERS / DIM` lines of `mixed`
    uint16_t* results;
    const char *state, *strongest;  // full-size KDA states in int8 have their second piece at `strongest`
    char* tokens;  // the buffer in the pool
    float* totals;  // of the tokens in the buffer; KDA: the products of the gates, one per key coordinate
#if KDA
    int64_t next_copy;
#endif

    __device__ __forceinline__ Place(const Inputs& in, const Pool& pool, const Layer& layer, uint16_t* out, int request,
                                     int number)
        : request(request) {
        const Member member = layer.members[number];
        head = member.head, rank = member.rank;
        slot = in.slots[request];
        filled = T == 1 ? *in.position : slot < 0 ? 0 : in.position[slot];
        line = request * (T * NUMBERS / DIM);
        results = reinterpret_cast<uint16_t*>(ahead<2 * DIM>(out, request * (T * HEADS) + head));
        const uint32_t shift = slot * layer.slot_rows;
        state = ahead<ROW>(pool.rows, member.first_row + shift);
#if MIXED
        strongest = ahead<ROW>(pool.rows, member.second_row + shift);
#else
        strongest = ahead<ROW>(pool.rows, layer.strongest_row + shift + head);
#endif
        tokens = ahead<ROW>(pool.rows, layer.buffer_row + shift + head * BUFFER_ROWS);
#if KDA
        totals = pool.totals + (int64_t(slot) * HEADS + head) * DIM, next_copy = layer.next_copy;
#else
        totals = reinterpret_cast<float*>(ahead<4 * PERIOD>(pool.totals, slot * HEADS + head));
#endif
    }
};

// Share out the states of a layer. A group has `WARPS` warps: a state of full size takes them all, one of rank 16 takes two
// and a smaller one takes one. The launch has a grid of groups, and the GPU starts them along `x` first:
// * One token: `x` counts the groups of a request. So full-size states, which mostly wait for memory, run next to small
//   ones, which mostly calculate.
// * Several tokens: `x` counts the requests, so states of one kind run at the same time. The code for all kinds together
//   (96 kB in int8) is probably too long for the instruction cache: mixed, a check of 4 tokens took 16% longer.
// The last two functions also get which part of the group they are, and the last one whether there is no state left for it.
template <class Full, class Middle, class Low>
__device__ __forceinline__ void share_out(const Inputs& in, const Pool& pool, const Layer& layer, uint16_t* out,
                                          Full full_size, Middle rank_16, Low low_rank) {
    const int request = T == 1 ? blockIdx.y : blockIdx.x, group = T == 1 ? blockIdx.x : blockIdx.y;
    if (group < layer.full) {
        full_size(Place(in, pool, layer, out, request, group));
        return;
    }
    int warp = (group - layer.full) * WARPS + (threadIdx.x >> 5), first = layer.full;
#if RANK_16
    if (same(warp < 2 * layer.middle)) {
        rank_16(threadIdx.x >> 6, Place(in, pool, layer, out, request, first + (warp >> 1)));
        return;
    }
    warp -= 2 * layer.middle, first += layer.middle;
#endif
    const bool idle = warp >= layer.low;  // some warps of the last group
    low_rank(threadIdx.x >> 5, Place(in, pool, layer, out, request, first + (idle ? 0 : warp)), idle);
}

// Waits for the other warp of a state of rank 16, but not for the rest of the group.
__device__ __forceinline__ void sync_pair() {
    if (same(threadIdx.x < 64))
        asm volatile("bar.sync 1, 64;" ::: "memory");
    else
        asm volatile("bar.sync 2, 64;" ::: "memory");
}
