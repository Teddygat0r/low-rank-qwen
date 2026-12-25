// One token for the states of a layer: read them, append `write | key` to their buffers. `delayed._append_kernel` in
// plain CUDA; `delayed.py` describes the layout of the pool.
//
// Main memory limits this kernel, so everything here serves to ask for a state's rows early and all at once:
// * One launch handles low-rank and full-size states. A job is a low-rank state or 32 lines of a full-size one. It is
//   one warp (32 threads) in a group of its own, so the hardware spreads the jobs and nothing waits for a neighbour.
// * As soon as a job knows its slot, the copy engine (TMA) fetches all its rows into the group's shared memory.
//   A thread's registers never hold them, so 16 to 32 jobs per SM (the GPU has 132) wait for memory at the same time.
// * The tensor cores multiply 16 rows at a time by the query and the key.
//
// Compiled with -DINT8=0/1 -DPERIOD=4/8 -DHEADS -DKEY_HEADS.
#include <cuda/ptx>
#include <cstdint>

namespace ptx = cuda::ptx;

constexpr int DIM = 128;                       // of keys and values
constexpr int GROUPS = 4;                      // of 32 numbers that share a scale in int8
constexpr int ROW = INT8 ? 272 : 512;          // bytes of a row of the pool: `left | right`, in int8 with 8 scales behind
constexpr int RIGHT = INT8 ? DIM : 2 * DIM;    // where `right` starts in a row
constexpr int LINE = INT8 ? DIM : 2 * DIM;     // bytes of a line of a full-size state
constexpr int SCALES = 2 * DIM;                // where the scales start in a row (int8)
constexpr int MAX_RANK = 8;
constexpr int LINES = 32;                      // of a full-size state, per job
constexpr int JOBS = DIM / LINES;              // per full-size state
constexpr int LINES_BYTES = INT8 ? LINES / 2 * ROW : LINES * LINE;
constexpr int STORED = LINES_BYTES > MAX_RANK * ROW ? LINES_BYTES : MAX_RANK * ROW;
constexpr float EMPTY = __builtin_huge_valf();

struct Member {
    int64_t first_row;  // of the state, in slot 0
    int head, rank;
};

struct Layer {
    int64_t slot_rows, buffer_row, strongest_row;  // rows per slot; where the buffers and strongest directions begin
    int full, low;                                 // how many heads have full-size and low-rank states, in this order in:
    Member members[HEADS];
};

struct Shared {
    alignas(16) char stored[STORED];
    alignas(16) char buffer[(PERIOD - 1) * ROW];
    // Query and key, cut into parts the tensor cores can take: planes 0-3 and 4-7 (see `cut`).
    alignas(16) char planes[8][INT8 ? DIM : 2 * DIM];
    float2 found[LINES];     // products of the lines of a full-size state with query and key
    float2 weights[16];      // what each row of `left` counts in the read with the query and with the key
    uint64_t arrived;
};

// ---- small things ----

__device__ __forceinline__ float low_bf16(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float high_bf16(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }

__device__ __forceinline__ uint32_t to_bf16x2(float low, float high) {
    uint32_t result;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(high), "f"(low));
    return result;
}

template <class T> __device__ __forceinline__ T load(const void* p) { return *static_cast<const T*>(p); }

// The sum of `x` over 2^(TO - FROM) threads.
template <int FROM = 0, int TO = 5> __device__ __forceinline__ float sum(float x) {
    for (int bit = FROM; bit < TO; bit++) x += __shfl_xor_sync(0xffffffffu, x, 1 << bit);
    return x;
}

template <int FROM = 0, int TO = 5> __device__ __forceinline__ float largest(float x) {
    for (int bit = FROM; bit < TO; bit++) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1 << bit));
    return x;
}

__device__ __forceinline__ void fetch(Shared& shared, void* to, const void* from, uint32_t bytes) {
    ptx::cp_async_bulk(ptx::space_cluster, ptx::space_global, to, from, bytes, &shared.arrived);
}

__device__ __forceinline__ void multiply(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void multiply(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

// ---- rows times query and key on the tensor cores ----

// A product takes 16 rows and 8 columns: columns 0-3 are parts of the query and 4-7 of the key. Of 4 threads with the
// same `lane / 4`, each holds the same 8 of every 32 numbers of a row, and of the parts; their order does not matter.
constexpr float FIXED = 8355711;  // 0x7f7f7f, the largest number with 3 signed digits to the base 256

// Cut 4 numbers of at most 1 (`query` before it is scaled by `scale`) into the parts, for `lane`'s place in the planes.
__device__ __forceinline__ void cut(Shared& shared, int first_plane, int lane, const float (&x)[4]) {
    if constexpr (INT8) {  // 3 digits, exact products: plane i counts 256^i
        uint32_t digits[4];
        for (int i = 0; i < 4; i++) digits[i] = (__float2int_rn(x[i] * FIXED) + 0x808080) ^ 0x808080;
        uint32_t low_a = __byte_perm(digits[0], digits[1], 0x5140), low_b = __byte_perm(digits[2], digits[3], 0x5140);
        uint32_t high_a = __byte_perm(digits[0], digits[1], 0x7362), high_b = __byte_perm(digits[2], digits[3], 0x7362);
        auto put = [&](int plane, uint32_t word) {
            *reinterpret_cast<uint32_t*>(&shared.planes[first_plane + plane][4 * lane]) = word;
        };
        put(0, __byte_perm(low_a, low_b, 0x5410));
        put(1, __byte_perm(low_a, low_b, 0x7632));
        put(2, __byte_perm(high_a, high_b, 0x5410));
        put(3, 0);
    } else {  // rounded to bfloat16, and what the rounding left over
        uint2 rough = {to_bf16x2(x[0], x[1]), to_bf16x2(x[2], x[3])};
        uint2 rest = {to_bf16x2(x[0] - low_bf16(rough.x), x[1] - high_bf16(rough.x)),
                      to_bf16x2(x[2] - low_bf16(rough.y), x[3] - high_bf16(rough.y))};
        *reinterpret_cast<uint2*>(&shared.planes[first_plane][8 * lane]) = rough;
        *reinterpret_cast<uint2*>(&shared.planes[first_plane + 1][8 * lane]) = rest;
    }
}

struct Parts {
    uint32_t words[INT8 ? 8 : 16];

    __device__ __forceinline__ Parts(const Shared& shared, int lane) {
        const char* plane = shared.planes[lane >> 2];
        const bool unused = !INT8 && (lane & 8);  // bfloat16 has 2 parts each
        for (int i = 0; i < 4; i++) {
            if constexpr (INT8) {
                uint2 x = load<uint2>(plane + 32 * i + 8 * (lane & 3));
                words[2 * i] = x.x, words[2 * i + 1] = x.y;
            } else {
                uint4 x = load<uint4>(plane + 64 * i + 16 * (lane & 3));
                words[4 * i] = unused ? 0 : x.x, words[4 * i + 1] = unused ? 0 : x.y;
                words[4 * i + 2] = unused ? 0 : x.z, words[4 * i + 3] = unused ? 0 : x.w;
            }
        }
    }
};

// 16 rows of 128 numbers times query and key. The caller names the rows `a = lane / 4` and `b = a + 8`, and where their
// scales are. Gives the products of these two rows: with the query where `lane % 4 == 0`, with the key where it is 2.
__device__ __forceinline__ float2 products(const Parts& parts, int lane, const char* a, const char* b,
                                           const char* scales_a, const char* scales_b) {
    if constexpr (INT8) {
        const bool odd = lane & 1;  // threads 0 and 2 have the first two digits, 1 and 3 the third
        const float first = odd ? 65536.f : 1.f, second = odd ? 0.f : 256.f;
        uint2 s_a = load<uint2>(scales_a), s_b = load<uint2>(scales_b);
        const float scale_a[4] = {low_bf16(s_a.x), high_bf16(s_a.x), low_bf16(s_a.y), high_bf16(s_a.y)};
        const float scale_b[4] = {low_bf16(s_b.x), high_bf16(s_b.x), low_bf16(s_b.y), high_bf16(s_b.y)};
        float2 total = {0, 0};
#pragma unroll
        for (int i = 0; i < GROUPS; i++) {
            uint2 x = load<uint2>(a + 32 * i + 8 * (lane & 3)), y = load<uint2>(b + 32 * i + 8 * (lane & 3));
            int c[4];
            multiply(c, {x.x, y.x, x.y, y.y}, parts.words[2 * i], parts.words[2 * i + 1]);
            total.x += (float(c[0]) * first + float(c[1]) * second) * scale_a[i];
            total.y += (float(c[2]) * first + float(c[3]) * second) * scale_b[i];
        }
        return {sum<0, 1>(total.x) * (1 / FIXED), sum<0, 1>(total.y) * (1 / FIXED)};
    } else {
        float c[4] = {0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            uint4 x = load<uint4>(a + 64 * i + 16 * (lane & 3)), y = load<uint4>(b + 64 * i + 16 * (lane & 3));
            multiply(c, {x.x, y.x, x.y, y.y}, parts.words[4 * i], parts.words[4 * i + 1]);
            multiply(c, {x.z, y.z, x.w, y.w}, parts.words[4 * i + 2], parts.words[4 * i + 3]);
        }
        return {c[0] + c[1], c[2] + c[3]};
    }
}

// ---- a new row ----

// Pack numbers that share a scale, `N` of them in this thread and 32 in 2^(5 - log2 N) threads, rounded at random but
// right on average.
template <int N> __device__ __forceinline__ void pack(const float (&x)[N], int (&numbers)[N], uint16_t& scale) {
    float most = 0;
    for (int i = 0; i < N; i++) most = fmaxf(most, fabsf(x[i]));
    most = largest<0, N == 4 ? 3 : 5>(most);
    const uint32_t rounded = to_bf16x2(fmaxf(most * (1 / 126.5f), 1e-30f), 0);
    const float inverse = 1 / low_bf16(rounded);
    for (int i = 0; i < N; i++) {
        const uint32_t noise = ((__float_as_uint(x[i]) * 2654435769u) >> 8) & 0xffff;  // the factor is 2^32 / golden ratio
        numbers[i] = __float2int_rd(x[i] * inverse + noise * (1 / 65536.f));
    }
    scale = rounded;
}

// Store half a row, 4 numbers per thread.
__device__ __forceinline__ void store_half(char* row, int half, int lane, const float (&x)[4]) {
    if constexpr (INT8) {
        int n[4];
        uint16_t scale;
        pack(x, n, scale);
        reinterpret_cast<uint32_t*>(row + half * DIM)[lane] =
            (n[0] & 0xff) | (n[1] & 0xff) << 8 | (n[2] & 0xff) << 16 | uint32_t(n[3]) << 24;
        if (lane % 8 == 0) reinterpret_cast<uint16_t*>(row + SCALES)[half * GROUPS + lane / 8] = scale;
    } else {
        reinterpret_cast<uint2*>(row + half * 2 * DIM)[lane] = {to_bf16x2(x[0], x[1]), to_bf16x2(x[2], x[3])};
    }
}

extern "C" __global__ void decode(const uint16_t* __restrict__ mixed, const uint16_t* __restrict__ a,
                                  const uint16_t* __restrict__ b, const float* __restrict__ A_log,
                                  const float* __restrict__ dt_bias, uint16_t* __restrict__ out, char* __restrict__ pool,
                                  float* __restrict__ totals, const int* __restrict__ slots,
                                  const int* __restrict__ position, float query_scale, int requests, const Layer layer) {
    __shared__ Shared shared;
    const int lane = threadIdx.x;

    // Full-size states first: they take the longest.
    const int full_jobs = requests * layer.full * JOBS;
    const bool full = blockIdx.x < full_jobs;
    const int job = full ? blockIdx.x / JOBS : blockIdx.x - full_jobs;
    const int part = full ? blockIdx.x % JOBS : 0;
    const int request = job % requests;
    const Member member = layer.members[job / requests + (full ? 0 : layer.full)];
    const int head = member.head, key_head = head / (HEADS / KEY_HEADS);

    // Everything whose address is known: a row of `mixed` is [queries of all key heads | keys | values of all heads].
    const uint16_t* row = mixed + int64_t(request) * (2 * KEY_HEADS + HEADS) * DIM;
    const int slot = slots[request], filled = *position;
    const uint2 raw_query = reinterpret_cast<const uint2*>(row + key_head * DIM)[lane];
    const uint2 raw_key = reinterpret_cast<const uint2*>(row + (KEY_HEADS + key_head) * DIM)[lane];
    const uint16_t* values = row + (2 * KEY_HEADS + head) * DIM;
    uint16_t* results = out + (int64_t(request) * HEADS + head) * DIM;
    uint2 raw_value;
    if (full)
        raw_value = {values[part * LINES + lane], 0};
    else
        raw_value = reinterpret_cast<const uint2*>(values)[lane];
    const float gate = low_bf16(a[request * HEADS + head]) + dt_bias[head];
    const float speed = A_log[head], strength = low_bf16(b[request * HEADS + head]);

    if (slot < 0) {  // padding
        if (full)
            results[part * LINES + lane] = 0;
        else
            reinterpret_cast<uint2*>(results)[lane] = {0, 0};
        return;
    }

    // The rows of the state.
    const int64_t shift = slot * layer.slot_rows;
    const char* state = pool + (member.first_row + shift) * ROW;
    char* buffer = pool + (layer.buffer_row + shift + head * PERIOD) * ROW;
    if (lane == 0) {
        const uint32_t stored_bytes = full ? LINES_BYTES : member.rank * ROW;
        ptx::mbarrier_init(&shared.arrived, 1);
        ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, &shared.arrived,
                                       stored_bytes + filled * ROW);
        fetch(shared, shared.stored, state + part * LINES_BYTES, stored_bytes);
        if (filled) fetch(shared, shared.buffer, buffer, filled * ROW);
    }
    uint2 raw_strongest = {0, 0};  // the right half of a low-rank state's first row, which int8 keeps elsewhere
    if (INT8 && !full)
        raw_strongest = reinterpret_cast<const uint2*>(pool + (layer.strongest_row + shift + head) * ROW)[lane];
    float* state_totals = totals + (int64_t(slot) * HEADS + head) * PERIOD;
    const int token = lane >> 2;
    const float total = token < filled ? state_totals[token] : EMPTY;
    __syncwarp();  // the barrier exists

    // Query, key and gates.
    float query[4] = {low_bf16(raw_query.x), high_bf16(raw_query.x), low_bf16(raw_query.y), high_bf16(raw_query.y)};
    float key[4] = {low_bf16(raw_key.x), high_bf16(raw_key.x), low_bf16(raw_key.y), high_bf16(raw_key.y)};
    float query_size = 0, key_size = 0, overlap = 0;
    for (int i = 0; i < 4; i++) {
        query_size += query[i] * query[i];
        key_size += key[i] * key[i];
        overlap += query[i] * key[i];
    }
    query_size = rsqrtf(sum(query_size) + 1e-6f), key_size = rsqrtf(sum(key_size) + 1e-6f);
    overlap = sum(overlap) * query_size * key_size * query_scale;
    for (int i = 0; i < 4; i++) query[i] *= query_size, key[i] *= key_size;
    const float softplus = gate <= 20 ? logf(1 + expf(gate)) : gate;
    const float log_decay = -expf(speed) * softplus, decay = expf(log_decay), beta = 1 / (1 + expf(-strength));
    cut(shared, 0, lane, query);
    cut(shared, 4, lane, key);
    // How much the stored rows count, and the token that this thread has.
    const float before = fminf(-largest<2, 5>(-total), 0.f);  // totals only fall
    const float stored_weight = expf(before), token_weight = expf(before - total);
    __syncwarp();
    const Parts parts(shared, lane);

    while (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_cta, &shared.arrived, 0)) {}

    // `right` of the stored rows and of the tokens, times query and key: what each row of `left` counts.
    const int quad = lane >> 2, last = PERIOD - 2;
    const char* token_row = shared.buffer + min(quad, last) * ROW;
    const char* stored_row = full ? token_row : shared.stored + quad * ROW;  // full-size states have none
    float2 weights = products(parts, lane, stored_row + RIGHT, token_row + RIGHT, stored_row + SCALES + 8,
                              token_row + SCALES + 8);
    const float unit = lane & 2 ? 1.f : query_scale;
    weights.x *= unit * stored_weight, weights.y *= unit * token_weight;
    if (INT8 && !full) {
        const float strongest[4] = {low_bf16(raw_strongest.x), high_bf16(raw_strongest.x), low_bf16(raw_strongest.y),
                                    high_bf16(raw_strongest.y)};
        float with_query = 0, with_key = 0;
        for (int i = 0; i < 4; i++) with_query += strongest[i] * query[i], with_key += strongest[i] * key[i];
        with_query = sum(with_query), with_key = sum(with_key);
        if (quad == 0) weights.x = (lane & 2 ? with_key : with_query) * unit * stored_weight;
    }
    if (!(lane & 1)) {
        reinterpret_cast<float*>(&shared.weights[quad])[lane >> 1 & 1] = weights.x;
        reinterpret_cast<float*>(&shared.weights[quad + 8])[lane >> 1 & 1] = weights.y;
    }

    char* new_row = buffer + filled * ROW;
    if (full) {
        // The thread's own line `part * 32 + lane` of the state, times query and key.
        for (int half = 0; half < 2; half++) {
            const int line_a = INT8 ? 2 * quad + half : quad + 16 * half, line_b = line_a + (INT8 ? 16 : 8);
            float2 found;
            if constexpr (INT8) {  // two lines per row
                const char *row_a = shared.stored + quad * ROW, *row_b = row_a + 8 * ROW;
                found = products(parts, lane, row_a + half * DIM, row_b + half * DIM, row_a + SCALES + 8 * half,
                                 row_b + SCALES + 8 * half);
            } else {
                found = products(parts, lane, shared.stored + line_a * LINE, shared.stored + line_b * LINE, nullptr, nullptr);
            }
            if (!(lane & 1)) {
                reinterpret_cast<float*>(&shared.found[line_a])[lane >> 1 & 1] = found.x * unit;
                reinterpret_cast<float*>(&shared.found[line_b])[lane >> 1 & 1] = found.y * unit;
            }
        }
        __syncwarp();
        float2 at = shared.found[lane];
        at.x *= stored_weight, at.y *= stored_weight;
        const int line = part * LINES + lane;
        for (int i = 0; i < filled; i++) {
            const char* token_left = shared.buffer + i * ROW;
            const float2 weight = shared.weights[8 + i];
            float x;
            if constexpr (INT8)
                x = float(load<int8_t>(token_left + line)) *
                    low_bf16(load<uint16_t>(token_left + SCALES + 2 * part));
            else
                x = low_bf16(load<uint16_t>(token_left + 2 * line));
            at.x += x * weight.x, at.y += x * weight.y;
        }
        // The delta rule S <- decay S + write key^T, with write = beta (value - decay S key).
        const float write[1] = {beta * (low_bf16(raw_value.x) - decay * at.y)};
        results[line] = to_bf16x2(decay * at.x + write[0] * overlap, 0);
        if constexpr (INT8) {
            int number[1];
            uint16_t scale;
            pack(write, number, scale);
            new_row[line] = number[0];
            if (lane == 0) reinterpret_cast<uint16_t*>(new_row + SCALES)[part] = scale;
        } else {
            reinterpret_cast<uint16_t*>(new_row)[line] = to_bf16x2(write[0], 0);
        }
    } else {
        __syncwarp();
        float at_query[4] = {0, 0, 0, 0}, at_key[4] = {0, 0, 0, 0};
        auto add_row = [&](const char* left, int index) {
            const float2 weight = shared.weights[index];
            if constexpr (INT8) {
                const uint32_t x = load<uint32_t>(left + 4 * lane);
                const float scale = low_bf16(load<uint16_t>(left + SCALES + 2 * (lane >> 3)));
                const float for_query = weight.x * scale, for_key = weight.y * scale;
                const float n[4] = {float(int8_t(x)), float(int8_t(x >> 8)), float(int8_t(x >> 16)), float(int8_t(x >> 24))};
                for (int i = 0; i < 4; i++) at_query[i] += n[i] * for_query, at_key[i] += n[i] * for_key;
            } else {
                const uint2 x = load<uint2>(left + 8 * lane);
                const float n[4] = {low_bf16(x.x), high_bf16(x.x), low_bf16(x.y), high_bf16(x.y)};
                for (int i = 0; i < 4; i++) at_query[i] += n[i] * weight.x, at_key[i] += n[i] * weight.y;
            }
        };
        if constexpr (INT8) {  // the first row is in bfloat16
            const uint2 x = load<uint2>(shared.stored + 8 * lane);
            const float2 weight = shared.weights[0];
            const float n[4] = {low_bf16(x.x), high_bf16(x.x), low_bf16(x.y), high_bf16(x.y)};
            for (int i = 0; i < 4; i++) at_query[i] = n[i] * weight.x, at_key[i] = n[i] * weight.y;
        }
        for (int i = INT8 ? 1 : 0; i < member.rank; i++) add_row(shared.stored + i * ROW, i);
        for (int i = 0; i < filled; i++) add_row(shared.buffer + i * ROW, 8 + i);

        const float value[4] = {low_bf16(raw_value.x), high_bf16(raw_value.x), low_bf16(raw_value.y),
                                high_bf16(raw_value.y)};
        float write[4], result[4];
        for (int i = 0; i < 4; i++) {
            write[i] = beta * (value[i] - decay * at_key[i]);
            result[i] = decay * at_query[i] + write[i] * overlap;
        }
        reinterpret_cast<uint2*>(results)[lane] = {to_bf16x2(result[0], result[1]), to_bf16x2(result[2], result[3])};
        store_half(new_row, 0, lane, write);
    }
    if (part == 0) {
        store_half(new_row, 1, lane, key);
        // The logarithm of the decay, at least that of 1e-30.
        if (lane == 0) state_totals[filled] = before + fmaxf(log_decay, -69.0775528f);
    }
}
