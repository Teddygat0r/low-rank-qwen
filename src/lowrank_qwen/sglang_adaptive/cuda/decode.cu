// One token for the states of a layer: read them, append `write | key` to their buffers. `delayed._append_kernel` in
// plain CUDA; `delayed.py` describes the layout of the pool.
//
// What limits this kernel is main memory first, then the number of instructions. Hence:
// * One launch handles low-rank and full-size states. A group of 4 warps (of 32 threads) takes one full-size state, of
//   which the setup is shared, 4 low-rank ones up to rank 8, one per warp, or 2 of rank 16, on two warps each. More and
//   smaller groups would take longer to start (the GPU starts about one per clock cycle).
// * As soon as a group knows the slot, the copy engine (TMA) fetches all rows of a state into its shared memory. No
//   registers wait for them, so an SM (the GPU has 132) has about 150 kB on the way at any time.
// * The tensor cores multiply 16 rows at a time by the query and the key. In int8 they take the stored numbers as they
//   are, and one product covers just the 32 columns that share a scale.
//
// Compiled with -DINT8=0/1 -DPERIOD=4/8 -DHEADS -DKEY_HEADS, and -DRANK_16=1 for layers with states of rank 16, so that
// the others do not pay for them.
//
// With -DKDA=1 for the states of `sglang_kda.store`, in bfloat16. Their gates have one number per key coordinate, which moves
// from the rows to the query and the key (`gate_channels`); after that all rows count the same.
#include <cuda/ptx>
#include <cstdint>

#ifndef KDA
#define KDA 0
#endif
static_assert(!(KDA && INT8));

namespace ptx = cuda::ptx;

constexpr int DIM = 128;                     // of keys and values
constexpr int WARPS = 4;                     // per group
constexpr int GROUPS = INT8 ? 4 : 1;         // of numbers with a scale of their own, in half a row
constexpr int ROW = INT8 ? 272 : 512;        // bytes of a row of the pool: `left | right`, in int8 with 8 scales behind
constexpr int HALF = INT8 ? DIM : 2 * DIM;   // bytes of `left`, of `right`, and of a line of a full-size state
constexpr int SCALES = 2 * DIM;              // where the scales start in a row (int8)
constexpr int MAX_RANK = 8;                  // of a state on one warp
constexpr int FULL_BYTES = INT8 ? DIM / 2 * ROW : DIM * HALF;
constexpr float EMPTY = __builtin_huge_valf();

struct Member {
    int64_t first_row;  // of the state, in slot 0
    int head, rank;
};

struct Layer {
    int64_t slot_rows, buffer_row, strongest_row;  // rows per slot; where the buffers and strongest directions begin
    int full, low;                                 // how many heads have full-size and low-rank states, in this order in
                                                   // `members`
    uint32_t full_inverse, low_inverse;            // 2^31 / full and 2^31 / low, rounded up
#if KDA
    int64_t next_copy;  // from one copy of the products of gates to the other, in numbers
#endif
#if RANK_16
    int middle;  // the same for states of rank 16, which stand between the two others in `members`
    uint32_t middle_inverse;
#endif
    Member members[HEADS];
};

// Query and key, each cut into two parts that the tensor cores can take: planes 0-1 and 2-3 (see `cut`).
struct Probe {
    alignas(16) uint32_t planes[4][INT8 ? 32 : 64];
};

struct Low {
    alignas(16) char stored[MAX_RANK * ROW];
    alignas(16) char buffer[(PERIOD - 1) * ROW];
    Probe probe;
    float2 weights[16][GROUPS];  // what each row of `left` (stored rows, then tokens) counts for query and key
    float2 first_weight;         // of the row in bfloat16 (int8)
    uint64_t arrived;
};

struct Gates {
    float decay, beta, stored_weight, overlap, unit;  // `unit`: see `Key`
};

struct Middle {  // rank 16
    alignas(16) char stored[16 * ROW];
    alignas(16) char buffer[(PERIOD - 1) * ROW];
    Probe probe;
    float2 weights[24][GROUPS];
    float2 first_weight;
    float token_weights[8];
    Gates gates;
    uint64_t arrived;
};

struct Full {
    alignas(16) char stored[FULL_BYTES];
    alignas(16) char buffer[(PERIOD - 1) * ROW];
    Probe probe;
    float2 weights[8][GROUPS];  // of the tokens
    alignas(16) Gates gates;
    float token_weights[8];
    uint64_t arrived;
};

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

template <class T> __device__ __forceinline__ T load(const void* p) { return *static_cast<const T*>(p); }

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

template <int TO = 5> __device__ __forceinline__ float largest(float x) {
    for (int bit = 0; bit < TO; bit++) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1 << bit));
    return x;
}

__device__ __forceinline__ void fetch(uint64_t* arrived, void* to, const void* from, uint32_t bytes) {
    // The state is not read again before the next token, so the cache may drop it first.
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(uint32_t(__cvta_generic_to_shared(to))), "l"(from), "r"(bytes),
                 "r"(uint32_t(__cvta_generic_to_shared(arrived))), "l"(policy) : "memory");
}

// The rows of a state: `stored_bytes` at `state`, and its tokens.
__device__ __forceinline__ void fetch_rows(uint64_t* arrived, char* stored, const char* state, uint32_t stored_bytes,
                                           char* buffer, const char* tokens, int filled) {
    ptx::mbarrier_init(arrived, 1);
    ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, arrived,
                                   stored_bytes + filled * ROW);
    fetch(arrived, stored, state, stored_bytes);
    if (filled) fetch(arrived, buffer, tokens, filled * ROW);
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
__device__ __forceinline__ void cut(Probe& probe, int plane, int lane, const float* x, float per_unit) {
    if constexpr (INT8) {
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

struct Parts {
    uint32_t words[INT8 ? 8 : 16];

    __device__ __forceinline__ Parts(const Probe& probe, int lane) {
        const bool used = lane < 16;
        const uint32_t* plane = probe.planes[(lane >> 2) & 3];
        for (int i = 0; i < (INT8 ? 2 : 4); i++) {
            const uint4 x = load<uint4>(INT8 ? plane + (lane & 3) * 8 + 4 * i : plane + 16 * i + (lane & 3) * 4);
            words[4 * i] = used ? x.x : 0, words[4 * i + 1] = used ? x.y : 0;
            words[4 * i + 2] = used ? x.z : 0, words[4 * i + 3] = used ? x.w : 0;
        }
    }
};

__device__ __forceinline__ void multiply(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Rows `rows_a + i * ROW` and `rows_b + i * ROW` (i < 8, and i <= last_b) of int8 times the numbers that the parts
// of query and key stand for. `scales_*` are those of this thread's two rows.
__device__ __forceinline__ float2 products_int8(const Parts& parts, int lane, const char* rows_a, const char* rows_b,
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
__device__ __forceinline__ float2 products_bf16(const Parts& parts, int lane, const char* a, const char* b) {
    float c[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint4 x = load<uint4>(a + 64 * i + 16 * (lane & 3)), y = load<uint4>(b + 64 * i + 16 * (lane & 3));
        multiply(c, {x.x, y.x, x.y, y.y}, parts.words[4 * i], parts.words[4 * i + 1]);
        multiply(c, {x.z, y.z, x.w, y.w}, parts.words[4 * i + 2], parts.words[4 * i + 3]);
    }
    return {c[0] + c[1], c[2] + c[3]};
}

// `right` of 8 stored rows and of the tokens, times query and key.
__device__ __forceinline__ float2 row_products(const Parts& parts, int lane, const char* stored, const char* buffer) {
    const int quad = lane >> 2, last = PERIOD - 2;
    if constexpr (INT8) {
        return products_int8(parts, lane, stored + HALF, buffer + HALF, load<uint2>(stored + quad * ROW + SCALES + 8),
                             load<uint2>(buffer + min(quad, last) * ROW + SCALES + 8), last);
    } else {
        return products_bf16(parts, lane, stored + quad * ROW + HALF, buffer + min(quad, last) * ROW + HALF);
    }
}

// What a row of `left` counts: `x` times its scales. For the two threads of a quad that have query and key.
__device__ __forceinline__ void store_weights(float2 (&weights)[GROUPS], const char* row, int lane, float x) {
    if constexpr (INT8) {
        const Four scales(load<uint2>(row + SCALES));
        for (int i = 0; i < GROUPS; i++) reinterpret_cast<float*>(&weights[i])[lane & 1] = x * scales[i];
    } else {
        reinterpret_cast<float*>(&weights[0])[lane & 1] = x;
    }
}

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

// Store half a row, 4 numbers per thread.
__device__ __forceinline__ void store_half(char* row, int half, int lane, const float* x) {
    if constexpr (INT8) {
        uint32_t n[4];
        const uint32_t scale = pack<4>(x, n);
        reinterpret_cast<uint32_t*>(row + half * HALF)[lane] =
            __byte_perm(__byte_perm(n[0], n[1], 0x0040), __byte_perm(n[2], n[3], 0x0040), 0x5410);
        if ((lane & 7) == 0) reinterpret_cast<uint16_t*>(row + SCALES + half * 8)[lane >> 3] = scale;
    } else {
        reinterpret_cast<uint2*>(row + half * HALF)[lane] = {to_bf16x2(x[0], x[1]), to_bf16x2(x[2], x[3])};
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
    const int *__restrict__ slots, *__restrict__ position;
    int requests;
    float query_scale;
#if KDA
    const uint32_t* __restrict__ marks;  // per slot: a bit for every token in the buffer, and in bit 16 the current copy
    float gate_bound, least_log_gate;    // 0 stands for no bound
#endif
};

struct Key {
    float key[4], query[4];  // of unit length, the query still to be scaled
    float overlap;
    float per_unit, unit;  // what `cut` multiplies by to use its whole range, and the inverse
};

__device__ __forceinline__ Key load_key(const uint16_t* row, int head, int lane, float query_scale) {
    const int key_head = head / (HEADS / KEY_HEADS);
    const uint2* queries = reinterpret_cast<const uint2*>(row + key_head * DIM);
    Four query(queries[lane]), key(queries[lane + KEY_HEADS * DIM / 4]);
    float query_size = 0, key_size = 0, overlap = 0;
    for (int i = 0; i < 4; i++) {
        query_size += query[i] * query[i];
        key_size += key[i] * key[i];
        overlap += query[i] * key[i];
    }
    query_size = inverse_root(sum(query_size) + 1e-6f);
    key_size = inverse_root(sum(key_size) + 1e-6f);
    Key result;
    result.overlap = sum(overlap) * query_size * key_size * query_scale;
    float most = 0;
    for (int i = 0; i < 4; i++) {
        result.query[i] = query[i] * query_size, result.key[i] = key[i] * key_size;
        if (INT8) most = fmaxf(most, fmaxf(fabsf(result.query[i]), fabsf(result.key[i])));
    }
    result.per_unit = result.unit = 1;
    if (INT8) {
        most = fmaxf(largest(most), 1e-6f) * 1.000001f;
        result.per_unit = FIXED * inverse(most), result.unit = most * (1 / FIXED);
    }
    return result;
}

// Decay and write strength. Also stores the token's entry of `totals`, given the total `before` it.
struct Decay {
    float logarithm, decay, beta;
};

__device__ __forceinline__ Decay load_decay(const Inputs& in, int request, int head) {
    const int i = request * HEADS + head;
    const float x = low_bf16(in.a[i]) + bias(in.dt_bias[head]), speed = in.A_log[head], strength = low_bf16(in.b[i]);
    const float softplus = x <= 20 ? fast_log(1 + fast_exp(x)) : x;
    const float logarithm = -fast_exp(speed) * softplus;
    return {logarithm, fast_exp(logarithm), inverse(1 + fast_exp(-strength))};
}

// The smallest of the totals of the tokens so far, of which this thread has `total`. They only fall.
__device__ __forceinline__ float total_before(float total) {
    float least = fminf(total, 0.f);
    for (int bit = 2; bit < 5; bit++) least = fminf(least, __shfl_xor_sync(0xffffffffu, least, 1 << bit));
    return least;
}

// ---- the two kinds of states ----

struct Pool {
    char* __restrict__ rows;
    float* __restrict__ totals;
};

struct Place {
    int request, head, rank, slot, filled;
    const uint16_t* row;  // of `mixed`: [queries of all key heads | keys | values of all heads]
    uint16_t* results;
    const char *state, *strongest;
    char* tokens;  // the buffer in the pool
    float* totals;  // of the tokens in the buffer; KDA: the products of the gates, one per key coordinate
#if KDA
    int64_t next_copy;
#endif

    // State number `job` of a batch, counted by the `count` members of the layer from `first` on and then by request:
    // the states of a request share its query, key and slot, which are then in the cache. `inverse`: see `Layer`.
    __device__ __forceinline__ Place(const Inputs& in, const Pool& pool, const Layer& layer, uint16_t* out, int first,
                                     int count, uint32_t inverse, uint32_t job) {
        request = (uint64_t(job) * inverse) >> 31;  // job / count
        const Member member = layer.members[first + job - request * count];
        head = member.head, rank = member.rank;
        slot = in.slots[request], filled = *in.position;
        row = in.mixed + int64_t(request) * (2 * KEY_HEADS + HEADS) * DIM;
        results = out + (request * HEADS + head) * DIM;
        const int64_t shift = slot * layer.slot_rows;
        state = pool.rows + (member.first_row + shift) * ROW;
        strongest = pool.rows + (layer.strongest_row + shift + head) * ROW;
        tokens = pool.rows + (layer.buffer_row + shift + head * PERIOD) * ROW;
#if KDA
        totals = pool.totals + (int64_t(slot) * HEADS + head) * DIM, next_copy = layer.next_copy;
#else
        totals = pool.totals + (slot * HEADS + head) * PERIOD;
#endif
    }
};

#if KDA
// The product `D` of the gates since the last write-back takes in this token's and is stored. Query and key are multiplied
// by it before they read anything, and the token's row keeps `new_key = key / D`.
__device__ __forceinline__ void gate_channels(Key& probe, float (&new_key)[4], const Place& at, const Inputs& in,
                                              uint32_t marks, int lane) {
    const bool second = marks >> 16 & 1;
    float* totals = at.totals + 4 * lane;
    const float4 old = load<float4>(totals + (second ? at.next_copy : 0));
    const Four a(reinterpret_cast<const uint2*>(in.a + (at.request * HEADS + at.head) * DIM)[lane]);
    const Bias* biases = in.dt_bias + at.head * DIM + 4 * lane;
    const float rate = fast_exp(in.A_log[at.head]), before[4] = {old.x, old.y, old.z, old.w};
    float now[4];
    for (int i = 0; i < 4; i++) {
        const float x = a[i] + bias(biases[i]);
        const float logarithm = in.gate_bound != 0 ? in.gate_bound * inverse(1 + fast_exp(-rate * x))
                                                   : -rate * (x <= 20 ? fast_log(1 + fast_exp(x)) : x);
        now[i] = before[i] * fast_exp(fmaxf(logarithm, in.least_log_gate));
        new_key[i] = probe.key[i] * inverse(now[i]);
        probe.key[i] *= now[i], probe.query[i] *= now[i];
    }
    *reinterpret_cast<float4*>(totals + (second ? 0 : at.next_copy)) = {now[0], now[1], now[2], now[3]};
}

__device__ __forceinline__ float write_strength(const Inputs& in, const Place& at) {
    return inverse(1 + fast_exp(-low_bf16(in.b[at.request * HEADS + at.head])));
}
#endif

__device__ __forceinline__ void low_rank(Low& shared, const Place& at, const Inputs& in, bool idle) {
    const int lane = threadIdx.x & 31, quad = lane >> 2;
    const bool absent = idle || at.slot < 0;
    if (lane == 0 && !absent)
        fetch_rows(&shared.arrived, shared.stored, at.state, at.rank * ROW, shared.buffer, at.tokens, at.filled);
    // Before the first return, or the compiler makes sure at every shuffle that the threads are still together.
    Key probe = load_key(at.row, at.head, lane, in.query_scale);
#if !KDA
    const float total = quad < at.filled && !absent ? at.totals[quad] : EMPTY;
    const float before = total_before(total);
#endif
    if (absent) {
        if (!idle) reinterpret_cast<uint2*>(at.results)[lane] = {0, 0};
        return;
    }
    uint2 raw_strongest;
    if (INT8) raw_strongest = reinterpret_cast<const uint2*>(at.strongest)[lane];
    const uint2 raw_value = reinterpret_cast<const uint2*>(at.row + (2 * KEY_HEADS + at.head) * DIM)[lane];
#if KDA
    const uint32_t marks = in.marks[at.slot];
    float new_key[4];
    gate_channels(probe, new_key, at, in, marks, lane);
    const Decay gate = {0, 1, write_strength(in, at)};
    const float stored_weight = 1, token_weight = marks >> quad & 1;
#else
    const Decay gate = load_decay(in, at.request, at.head);
    const float stored_weight = fast_exp(before), token_weight = fast_exp(before - total);
    const float(&new_key)[4] = probe.key;
#endif
    cut(shared.probe, 0, lane, probe.query, probe.per_unit);
    cut(shared.probe, 2, lane, probe.key, probe.per_unit);
    __syncwarp();
    const Parts parts(shared.probe, lane);

    char* new_row = at.tokens + at.filled * ROW;
    store_half(new_row, 1, lane, new_key);
#if !KDA
    if (lane == 0) at.totals[at.filled] = before + fmaxf(gate.logarithm, -69.0775528f);  // the decay is at least 1e-30
#endif

    wait(&shared.arrived);
    const float unit = lane & 1 ? 1.f : in.query_scale;
    const float2 found = row_products(parts, lane, shared.stored, shared.buffer);
    if (!(lane & 2)) {
        store_weights(shared.weights[quad], shared.stored + quad * ROW, lane, found.x * unit * probe.unit * stored_weight);
        if (quad < PERIOD - 1)
            store_weights(shared.weights[quad + 8], shared.buffer + quad * ROW, lane, found.y * unit * probe.unit * token_weight);
    }
    if constexpr (INT8) {  // the first stored row is in bfloat16
        const Four x(raw_strongest);
        float with_query = 0, with_key = 0;
        for (int i = 0; i < 4; i++) with_query += x[i] * probe.query[i], with_key += x[i] * probe.key[i];
        // Even threads sum the products with the query, odd ones those with the key.
        const float other = __shfl_xor_sync(0xffffffffu, lane & 1 ? with_query : with_key, 1);
        const float mine = sum<1>((lane & 1 ? with_key : with_query) + other);
        if (lane < 2) reinterpret_cast<float*>(&shared.first_weight)[lane] = mine * unit * stored_weight;
    }
    __syncwarp();

    float at_query[4] = {0, 0, 0, 0}, at_key[4] = {0, 0, 0, 0};
    auto add_row = [&](const char* left, const float2* weights) {
        if constexpr (INT8) {
            const float2 weight = weights[lane >> 3];
            const uint32_t x = load<uint32_t>(left + 4 * lane);
            const float n[4] = {signed_byte<0>(x), signed_byte<1>(x), signed_byte<2>(x), float(int32_t(x) >> 24)};
            for (int i = 0; i < 4; i++) at_query[i] += n[i] * weight.x, at_key[i] += n[i] * weight.y;
        } else {
            const Four n(load<uint2>(left + 8 * lane));
            for (int i = 0; i < 4; i++) at_query[i] += n[i] * weights->x, at_key[i] += n[i] * weights->y;
        }
    };
    if constexpr (INT8) {
        const Four n(load<uint2>(shared.stored + 8 * lane));
        for (int i = 0; i < 4; i++) at_query[i] = n[i] * shared.first_weight.x, at_key[i] = n[i] * shared.first_weight.y;
    } else {
        add_row(shared.stored, shared.weights[0]);
    }
#pragma unroll
    for (int i = 1; i < 4; i++) add_row(shared.stored + i * ROW, shared.weights[i]);
    if (at.rank > 4) {
#pragma unroll
        for (int i = 4; i < 8; i++) add_row(shared.stored + i * ROW, shared.weights[i]);
    }
#pragma unroll 1
    for (int i = 0; i < at.filled; i++) add_row(shared.buffer + i * ROW, shared.weights[8 + i]);

    // The delta rule S <- decay S + write key^T, with write = beta (value - decay S key).
    const Four value(raw_value);
    float write[4], result[4];
    for (int i = 0; i < 4; i++) {
        write[i] = gate.beta * (value[i] - gate.decay * at_key[i]);
        result[i] = gate.decay * at_query[i] + write[i] * probe.overlap;
    }
    reinterpret_cast<uint2*>(at.results)[lane] = {to_bf16x2(result[0], result[1]), to_bf16x2(result[2], result[3])};
    store_half(new_row, 0, lane, write);
}

// A state of rank 16 on two warps, side by side with another one. The first warp multiplies the stored rows by query and
// key, the second the tokens. Then each makes half of the numbers.
__device__ __forceinline__ void rank_16(Middle& shared, const Place& at, const Inputs& in, bool idle) {
    const int half = (threadIdx.x >> 5) & 1, lane = threadIdx.x & 31, quad = lane >> 2, slot = lane & 3;
    uint32_t* result = reinterpret_cast<uint32_t*>(at.results) + 32 * half + lane;
    if (idle) return;  // the other state does not wait for threads that have returned
    if (at.slot < 0) {
        *result = 0;
        return;
    }
    const uint32_t raw_value =
        reinterpret_cast<const uint32_t*>(at.row + (2 * KEY_HEADS + at.head) * DIM)[32 * half + lane];
    char* new_row = at.tokens + at.filled * ROW;
    float2 first = {0, 0};
    if (half == 0) {
        if (lane == 0)
            fetch_rows(&shared.arrived, shared.stored, at.state, 16 * ROW, shared.buffer, at.tokens, at.filled);
        uint2 raw_strongest;
        if (INT8) raw_strongest = reinterpret_cast<const uint2*>(at.strongest)[lane];
        Key probe = load_key(at.row, at.head, lane, in.query_scale);
#if KDA
        float new_key[4];
        gate_channels(probe, new_key, at, in, in.marks[at.slot], lane);
#else
        const float(&new_key)[4] = probe.key;
#endif
        cut(shared.probe, 0, lane, probe.query, probe.per_unit);
        cut(shared.probe, 2, lane, probe.key, probe.per_unit);
        if (lane == 0) shared.gates.overlap = probe.overlap, shared.gates.unit = probe.unit;
        store_half(new_row, 1, lane, new_key);
        if constexpr (INT8) {  // the first stored row is in bfloat16
            const Four x(raw_strongest);
            for (int i = 0; i < 4; i++) first.x += x[i] * probe.query[i], first.y += x[i] * probe.key[i];
            first.x = sum(first.x) * in.query_scale, first.y = sum(first.y);
        }
    } else {
#if KDA
        if (slot == 0) shared.token_weights[quad] = in.marks[at.slot] >> quad & 1;
        if (lane == 0) shared.gates.decay = shared.gates.stored_weight = 1, shared.gates.beta = write_strength(in, at);
#else
        const float total = quad < at.filled ? at.totals[quad] : EMPTY;
        const Decay gate = load_decay(in, at.request, at.head);
        const float before = total_before(total);
        if (slot == 0) shared.token_weights[quad] = fast_exp(before - total);
        if (lane == 0) {
            shared.gates.decay = gate.decay, shared.gates.beta = gate.beta;
            shared.gates.stored_weight = fast_exp(before);
            at.totals[at.filled] = before + fmaxf(gate.logarithm, -69.0775528f);  // the decay is at least 1e-30
        }
#endif
    }
    __syncthreads();
    const Parts parts(shared.probe, lane);
    const Gates gates = shared.gates;
    wait(&shared.arrived);

    const float unit = slot & 1 ? gates.unit : in.query_scale * gates.unit;
    if (half == 0) {
        float2 found;
        const char *own = shared.stored + quad * ROW, *own_8 = own + 8 * ROW;
        if constexpr (INT8) {
            found = products_int8(parts, lane, shared.stored + HALF, shared.stored + 8 * ROW + HALF,
                                  load<uint2>(own + SCALES + 8), load<uint2>(own_8 + SCALES + 8));
            if (lane == 0) shared.first_weight = {first.x * gates.stored_weight, first.y * gates.stored_weight};
        } else {
            found = products_bf16(parts, lane, own + HALF, own_8 + HALF);
        }
        if (slot < 2) {
            store_weights(shared.weights[quad], own, lane, found.x * unit * gates.stored_weight);
            store_weights(shared.weights[quad + 8], own_8, lane, found.y * unit * gates.stored_weight);
        }
    } else if (at.filled) {
        const float2 found = row_products(parts, lane, shared.stored, shared.buffer);  // only the tokens matter
        if (slot < 2 && quad < PERIOD - 1)
            store_weights(shared.weights[quad + 16], shared.buffer + quad * ROW, lane,
                          found.y * unit * shared.token_weights[quad]);
    }
    __syncthreads();

    float at_query[2] = {0, 0}, at_key[2] = {0, 0};
    const int group = INT8 ? 2 * half + (lane >> 4) : 0, bytes = INT8 ? 2 : 4, place = (32 * half + lane) * bytes;
    auto add_row = [&](const char* left, const float2* weights) {
        const float2 weight = weights[group];
        float n[2];
        if constexpr (INT8) {
            const uint32_t x = load<uint16_t>(left + place);
            n[0] = signed_byte<0>(x), n[1] = signed_byte<1>(x);
        } else {
            const uint32_t x = load<uint32_t>(left + place);
            n[0] = low_bf16(x), n[1] = high_bf16(x);
        }
        for (int i = 0; i < 2; i++) at_query[i] += n[i] * weight.x, at_key[i] += n[i] * weight.y;
    };
    if constexpr (INT8) {
        const uint32_t x = load<uint32_t>(shared.stored + 2 * place);
        const float n[2] = {low_bf16(x), high_bf16(x)};
        for (int i = 0; i < 2; i++) at_query[i] = n[i] * shared.first_weight.x, at_key[i] = n[i] * shared.first_weight.y;
    } else {
        add_row(shared.stored, shared.weights[0]);
    }
#pragma unroll
    for (int i = 1; i < 16; i++) add_row(shared.stored + i * ROW, shared.weights[i]);
#pragma unroll 1
    for (int i = 0; i < at.filled; i++) add_row(shared.buffer + i * ROW, shared.weights[16 + i]);

    // The delta rule S <- decay S + write key^T, with write = beta (value - decay S key).
    const float value[2] = {low_bf16(raw_value), high_bf16(raw_value)};
    float write[2], sum_of[2];
    for (int i = 0; i < 2; i++) {
        write[i] = gates.beta * (value[i] - gates.decay * at_key[i]);
        sum_of[i] = gates.decay * at_query[i] + write[i] * gates.overlap;
    }
    *result = to_bf16x2(sum_of[0], sum_of[1]);
    if constexpr (INT8) {
        uint32_t numbers[2];
        const uint32_t scale = pack<2>(write, numbers);
        reinterpret_cast<uint16_t*>(new_row)[32 * half + lane] = __byte_perm(numbers[0], numbers[1], 0x0040);
        if ((lane & 15) == 0) reinterpret_cast<uint16_t*>(new_row + SCALES)[group] = scale;
    } else {
        reinterpret_cast<uint32_t*>(new_row)[32 * half + lane] = to_bf16x2(write[0], write[1]);
    }
}

__device__ __forceinline__ void full_size(Full& shared, const Place& at, const Inputs& in) {
    if (at.slot < 0) {
        at.results[threadIdx.x] = 0;
        return;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, quad = lane >> 2, slot = lane & 3;
    // The line of this thread. The quad's 4 lines are those whose products its threads get.
    const int line = 32 * warp + (INT8 ? 2 * quad + (slot & 1 ? 16 : 0) + (slot >> 1)
                                       : quad + (slot & 1 ? 8 : 0) + (slot >> 1) * 16);
    const uint32_t raw_value = at.row[(2 * KEY_HEADS + at.head) * DIM + line];
    char* new_row = at.tokens + at.filled * ROW;
    if (warp == 0) {
        if (lane == 0)
            fetch_rows(&shared.arrived, shared.stored, at.state, FULL_BYTES, shared.buffer, at.tokens, at.filled);
        Key probe = load_key(at.row, at.head, lane, in.query_scale);
#if KDA
        float new_key[4];
        gate_channels(probe, new_key, at, in, in.marks[at.slot], lane);
#else
        const float(&new_key)[4] = probe.key;
#endif
        cut(shared.probe, 0, lane, probe.query, probe.per_unit);
        cut(shared.probe, 2, lane, probe.key, probe.per_unit);
        if (lane == 0) shared.gates.overlap = probe.overlap, shared.gates.unit = probe.unit;
        store_half(new_row, 1, lane, new_key);
    } else if (warp == 1) {
#if KDA
        if (slot == 0) shared.token_weights[quad] = in.marks[at.slot] >> quad & 1;
        if (lane == 0) shared.gates.decay = shared.gates.stored_weight = 1, shared.gates.beta = write_strength(in, at);
#else
        const float total = quad < at.filled ? at.totals[quad] : EMPTY;
        const Decay gate = load_decay(in, at.request, at.head);
        const float before = total_before(total);
        if (slot == 0) shared.token_weights[quad] = fast_exp(before - total);
        if (lane == 0) {
            shared.gates.decay = gate.decay, shared.gates.beta = gate.beta;
            shared.gates.stored_weight = fast_exp(before);
            at.totals[at.filled] = before + fmaxf(gate.logarithm, -69.0775528f);  // the decay is at least 1e-30
        }
#endif
    }
    __syncthreads();
    const Parts parts(shared.probe, lane);
    const Gates gates = shared.gates;
    wait(&shared.arrived);

    const float unit = slot & 1 ? gates.unit : in.query_scale * gates.unit;
    if (warp == 3 && at.filled) {
        const float2 found = row_products(parts, lane, shared.stored, shared.buffer);  // only the tokens matter
        if (slot < 2 && quad < PERIOD - 1)
            store_weights(shared.weights[quad], shared.buffer + quad * ROW, lane,
                          found.y * unit * shared.token_weights[quad]);
    }
    float2 found[2];
#pragma unroll
    for (int half = 0; half < 2; half++) {
        if constexpr (INT8) {  // two lines per row
            const char *rows = shared.stored + 16 * warp * ROW, *own = rows + quad * ROW + SCALES + 8 * half;
            found[half] = products_int8(parts, lane, rows + half * HALF, rows + 8 * ROW + half * HALF, load<uint2>(own),
                                        load<uint2>(own + 8 * ROW));
        } else {
            const char* own = shared.stored + (32 * warp + 16 * half + quad) * HALF;
            found[half] = products_bf16(parts, lane, own, own + 8 * HALF);
        }
    }
    const float times = unit * gates.stored_weight;
    // Each quad has the products of its 4 lines, one thread those with the query and one those with the key. Hand them out,
    // by way of this warp's part of the state, which is no longer needed.
    float4(*handed)[2] = reinterpret_cast<float4(*)[2]>(shared.stored + warp * (FULL_BYTES / WARPS));
    if (slot < 2) handed[quad][slot] = {found[0].x * times, found[0].y * times, found[1].x * times, found[1].y * times};
    if (at.filled)
        __syncthreads();
    else
        __syncwarp();
    float at_query = reinterpret_cast<const float*>(&handed[quad][0])[slot];
    float at_key = reinterpret_cast<const float*>(&handed[quad][1])[slot];
#pragma unroll 1
    for (int i = 0; i < at.filled; i++) {
        const float2 weight = shared.weights[i][INT8 ? warp : 0];
        const char* left = shared.buffer + i * ROW;
        const float x = INT8 ? float(load<int8_t>(left + line)) : low_bf16(load<uint16_t>(left + 2 * line));
        at_query += x * weight.x, at_key += x * weight.y;
    }

    // The delta rule S <- decay S + write key^T, with write = beta (value - decay S key).
    const float write = gates.beta * (low_bf16(raw_value) - gates.decay * at_key);
    at.results[line] = to_bf16x2(gates.decay * at_query + write * gates.overlap, 0);
    if constexpr (INT8) {
        uint32_t number[1];
        const uint32_t scale = pack<1>(&write, number);
        new_row[line] = number[0];
        if (lane == 0) reinterpret_cast<uint16_t*>(new_row + SCALES)[warp] = scale;
    } else {
        reinterpret_cast<uint16_t*>(new_row)[line] = to_bf16x2(write, 0);
    }
}

extern "C" __global__ void decode(const uint16_t* __restrict__ mixed, const uint16_t* __restrict__ a,
                                  const uint16_t* __restrict__ b, const float* __restrict__ A_log,
                                  const Bias* __restrict__ dt_bias, uint16_t* __restrict__ out, char* __restrict__ pool,
                                  float* __restrict__ totals, const int* __restrict__ slots,
                                  const int* __restrict__ position, float query_scale, int requests,
#if KDA
                                  const uint32_t* __restrict__ marks, float gate_bound, float least_log_gate,
#endif
                                  const Layer layer) {
    __shared__ union {
        Low low[WARPS];
        Full full;
#if RANK_16
        Middle middle[WARPS / 2];
#endif
    } shared;
    const Inputs in = {mixed, a, b, A_log, dt_bias, slots, position, requests, query_scale,
#if KDA
                       marks, gate_bound, least_log_gate
#endif
    };
    // Full-size states first: they take the longest.
    const int full_groups = requests * layer.full;
    if (blockIdx.x < full_groups) {
        full_size(shared.full, Place(in, {pool, totals}, layer, out, 0, layer.full, layer.full_inverse, blockIdx.x), in);
        return;
    }
    int before = full_groups, first = layer.full;  // groups and members
#if RANK_16
    const int middle_groups = (requests * layer.middle + 1) / 2;
    if (blockIdx.x < full_groups + middle_groups) {
        const int pair = threadIdx.x >> 6, job = (blockIdx.x - full_groups) * 2 + pair;
        const bool idle = job >= requests * layer.middle;
        const Place at(in, {pool, totals}, layer, out, first, layer.middle, layer.middle_inverse, idle ? 0 : job);
        rank_16(shared.middle[pair], at, in, idle);
        return;
    }
    before += middle_groups, first += layer.middle;
#endif
    {
        const int warp = threadIdx.x >> 5, job = (blockIdx.x - before) * WARPS + warp;
        const bool idle = job >= requests * layer.low;  // some warps of the last group
        const Place at(in, {pool, totals}, layer, out, first, layer.low, layer.low_inverse, idle ? 0 : job);
        low_rank(shared.low[warp], at, in, idle);
    }
}
