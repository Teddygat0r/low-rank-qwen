// One token for the states of a layer: read them, append `write | key` to their buffers. `delayed._append_kernel` in
// plain CUDA; `delayed.py` describes the layout of the pool.
//
// What limits this kernel is main memory, and next to it how long a state occupies its group. For 256 requests in int8
// (4B, average rank 16) loading alone takes 0.29 ms per token, calculating alone 0.32 and both together 0.42. Hence:
// * One launch handles low-rank and full-size states. A group of 4 warps (of 32 threads) takes one full-size state, of
//   which the setup is shared, or up to 4 low-rank ones: one warp for each up to rank 8, two for rank 16. More and smaller
//   groups would take longer to start (the GPU starts about one per clock cycle).
// * As soon as a group knows the slot, the copy engine (TMA) fetches all rows of a state into its shared memory. No
//   registers wait for them, so an SM (the GPU has 132) has about 150 kB on the way at any time.
// * The small loads (query, key, value, gates) take as long as the large one. So a warp starts them all, as far as it can
//   even before it knows the slot, and only then calculates.
// * The tensor cores multiply 16 rows at a time by the query and the key. In int8 they take the stored numbers as they
//   are, and one product covers just the 32 columns that share a scale.
#include "state.h"

struct Low {
    alignas(16) char stored[MAX_RANK * ROW];
    alignas(16) char buffer[(PERIOD - 1) * TOKEN_ROW];
    Probe probe;
#if MIXED
    ProbeFor<false> token_probe;  // query and key once more, as rows in bfloat16 need them
#endif
    float2 weights[16][GROUPS];  // what each row of `left` (stored rows, then tokens) counts for query and key
    float2 first_weight;         // of the row in bfloat16 (int8)
    uint64_t arrived;
};

struct Gates {
    float decay, beta, stored_weight, overlap, unit;  // `unit`: see `Key`
};

struct Middle {  // rank 16
    alignas(16) char stored[16 * ROW];
    alignas(16) char buffer[(PERIOD - 1) * TOKEN_ROW];
    Probe probe;
#if MIXED
    ProbeFor<false> token_probe;
#endif
    float2 weights[24][GROUPS];
    float2 first_weight;
    float token_weights[8];
    Gates gates;
    uint64_t arrived;
};

struct Full {
#if MIXED
    alignas(16) char stored[BY_KEY];  // see `full_layout.h`
#else
    alignas(16) char stored[FULL_BYTES];
#endif
    alignas(16) char buffer[(PERIOD - 1) * TOKEN_ROW];
    Probe probe;
#if MIXED
    ProbeFor<false> token_probe;
    float2 direction_weights[DIRECTIONS];
    float2 shifts;  // what all lines have too much of, for the query and the key
#endif
    float2 weights[8][GROUPS];  // of the tokens
    alignas(16) Gates gates;
    float token_weights[8];
    uint64_t arrived;
};

// ---- rows times query and key ----

#if MIXED
// `right` of the tokens, in bfloat16, times query and key. A product has 16 rows, so all are there twice.
template <class Shared>
__device__ __forceinline__ float token_products(const Shared& shared, const Parts&, int lane) {
    const char* own = shared.buffer + min(lane >> 2, PERIOD - 2) * TOKEN_ROW + TOKEN_RIGHT;
    return products_bf16(PartsFor<false>(shared.token_probe, lane), lane, own, own).x;
}
#endif

// `right` of 8 stored rows and of the tokens, times query and key.
template <class Shared>
__device__ __forceinline__ float2 row_products(const Shared& shared, const Parts& parts, int lane) {
    const char *stored = shared.stored, *buffer = shared.buffer;
    const int quad = lane >> 2, last = PERIOD - 2;
#if MIXED
    const uint2 scales = load<uint2>(stored + quad * ROW + SCALES + 8);
    return {products_int8(parts, lane, stored + HALF, stored + HALF, scales, scales).x, token_products(shared, parts, lane)};
#endif
    if constexpr (INT8) {
        return products_int8(parts, lane, stored + HALF, buffer + HALF, load<uint2>(stored + quad * ROW + SCALES + 8),
                             load<uint2>(buffer + min(quad, last) * ROW + SCALES + 8), last);
    } else {
        return products_bf16(parts, lane, stored + quad * ROW + HALF, buffer + min(quad, last) * ROW + HALF);
    }
}

#if !MIXED
template <class Shared>
__device__ __forceinline__ float token_products(const Shared& shared, const Parts& parts, int lane) {
    return row_products(shared, parts, lane).y;
}
#endif

// What a row of `left` counts: `x` times its scales, which start at byte `SCALES_AT`. For the two threads of a quad that
// have query and key.
template <int SCALES_AT = SCALES>
__device__ __forceinline__ void store_weights(float2 (&weights)[GROUPS], const char* row, int lane, float x) {
    if constexpr (INT8) {
        const Four scales(load<uint2>(row + SCALES_AT));
        for (int i = 0; i < GROUPS; i++) reinterpret_cast<float*>(&weights[i])[lane & 1] = x * scales[i];
    } else {
        reinterpret_cast<float*>(&weights[0])[lane & 1] = x;
    }
}

// ---- what a token brings ----

struct Key {
    float key[4], query[4];  // of unit length, the query still to be scaled
    float overlap;
    float per_unit, unit;  // what `cut` multiplies by to use its whole range, and the inverse
};

struct RawKey {
    uint2 query, key;
};

__device__ __forceinline__ RawKey load_raw_key(const Inputs& in, const Place& at, int lane) {
    const uint32_t line = at.line + uint32_t(at.head) / (HEADS / KEY_HEADS);
    const uint2* query = reinterpret_cast<const uint2*>(ahead<8>(in.mixed, line * (DIM / 4) + lane));
    return {query[0], query[KEY_HEADS * DIM / 4]};
}

// `N` of the numbers of the value.
template <int N, class Raw> __device__ __forceinline__ Raw load_raw_value(const Inputs& in, const Place& at, int place) {
    return load<Raw>(ahead<2 * N>(in.mixed, (at.line + 2 * KEY_HEADS + at.head) * (DIM / N) + place));
}

__device__ __forceinline__ Key unit_key(const RawKey& raw, float query_scale) {
    const Four query(raw.query), key(raw.key);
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
        if (INT8 && !KDA) most = fmaxf(most, fmaxf(fabsf(result.query[i]), fabsf(result.key[i])));
    }
    result.per_unit = result.unit = 1;
    if (INT8 && !KDA) {  // for KDA, `gate_channels` does it
        most = fmaxf(largest(most), 1e-6f) * 1.000001f;
        result.per_unit = FIXED * inverse(most), result.unit = most * (1 / FIXED);
    }
    return result;
}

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
    if (INT8) {  // `D`, and with it both, may be as small as 1e-35
        float most = 0;
        for (int i = 0; i < 4; i++) most = fmaxf(most, fmaxf(fabsf(probe.query[i]), fabsf(probe.key[i])));
        most = fmaxf(largest(most), 1e-30f) * 1.000001f;
        probe.per_unit = FIXED * inverse(most), probe.unit = most * (1 / FIXED);
    }
}
#endif

// Query and key, cut into the parts that the tensor cores take, for all threads that multiply rows by them.
template <class Shared> __device__ __forceinline__ void hand_over(Shared& shared, const Key& probe, int lane) {
    cut(shared.probe, 0, lane, probe.query, probe.per_unit);
    cut(shared.probe, 2, lane, probe.key, probe.per_unit);
#if MIXED
    cut(shared.token_probe, 0, lane, probe.query, 1);
    cut(shared.token_probe, 2, lane, probe.key, 1);
#endif
}

// For states on several warps: one of them hands over what does not depend on query and key.
__device__ __forceinline__ void share_gates(Gates& gates, float (&token_weights)[8], const Place& at, const Inputs& in,
                                            const RawDecay& raw, int lane) {
    const int quad = lane >> 2;
    const Decay gate = decay_of(raw);
#if KDA
    const float stored_weight = 1, token_weight = in.marks[at.slot] >> quad & 1;
#else
    const float total = quad < at.filled ? at.totals[quad] : EMPTY, before = total_before(total);
    const float stored_weight = fast_exp(before), token_weight = fast_exp(before - total);
    if (lane == 0) at.totals[at.filled] = before + fmaxf(gate.logarithm, -69.0775528f);  // the decay is at least 1e-30
#endif
    if ((lane & 3) == 0) token_weights[quad] = token_weight;
    if (lane == 0) gates.decay = gate.decay, gates.beta = gate.beta, gates.stored_weight = stored_weight;
}

// ---- the kinds of states ----

__device__ __forceinline__ void low_rank(Low& shared, const Place& at, const Inputs& in, bool idle) {
    const int lane = threadIdx.x & 31, quad = lane >> 2;
    const RawKey raw_key = load_raw_key(in, at, lane);
    const uint2 raw_value = load_raw_value<4, uint2>(in, at, lane);
    const RawDecay raw_decay = load_raw_decay(in, at.request, at.head);
    if (same(idle || at.slot < 0)) {
        if (!idle) reinterpret_cast<uint2*>(at.results)[lane] = {0, 0};
        return;
    }
    // All loads from main memory at once, then what does not need them.
    if (lane == 0)
        fetch_rows(&shared.arrived, shared.stored, at.state, at.rank * ROW, shared.buffer, at.tokens, at.filled);
    uint2 raw_strongest;
    if (INT8) raw_strongest = reinterpret_cast<const uint2*>(at.strongest)[lane];
#if !KDA
    const float total = quad < at.filled ? at.totals[quad] : EMPTY;
#endif
    Key probe = unit_key(raw_key, in.query_scale);
#if KDA
    const uint32_t marks = in.marks[at.slot];
    float new_key[4];
    gate_channels(probe, new_key, at, in, marks, lane);
#else
    const float(&new_key)[4] = probe.key;
#endif
    hand_over(shared, probe, lane);
    __syncwarp();
    const Parts parts(shared.probe, lane);
    char* new_row = ahead<TOKEN_ROW>(at.tokens, at.filled);
    store_half(new_row, 1, lane, new_key);

    const Decay gate = decay_of(raw_decay);
#if KDA
    const float stored_weight = 1, token_weight = marks >> quad & 1;
#else
    const float before = total_before(total);
    const float stored_weight = fast_exp(before), token_weight = fast_exp(before - total);
    if (lane == 0) at.totals[at.filled] = before + fmaxf(gate.logarithm, -69.0775528f);  // the decay is at least 1e-30
#endif
    wait(&shared.arrived);
    const float unit = lane & 1 ? 1.f : in.query_scale;
    const float token_unit = MIXED ? 1.f : probe.unit;
    const float2 found = row_products(shared, parts, lane);
    if (!(lane & 2)) {
        store_weights(shared.weights[quad], shared.stored + quad * ROW, lane, found.x * unit * probe.unit * stored_weight);
        if (quad < PERIOD - 1)
            store_weights<TOKEN_SCALES>(shared.weights[quad + 8], shared.buffer + quad * TOKEN_ROW, lane,
                                        found.y * unit * token_unit * token_weight);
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
    for (int i = 0; i < at.filled; i++) add_row(shared.buffer + i * TOKEN_ROW, shared.weights[8 + i]);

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

// A state of rank 16 on two warps, side by side with others. The first warp multiplies the stored rows by query and
// key, the second the tokens. Then each makes half of the numbers.
__device__ __forceinline__ void rank_16(Middle& shared, const Place& at, const Inputs& in) {
    const int half = (threadIdx.x >> 5) & 1, lane = threadIdx.x & 31, quad = lane >> 2, slot = lane & 3;
    uint32_t* result = reinterpret_cast<uint32_t*>(at.results) + 32 * half + lane;
    const uint32_t raw_value = load_raw_value<2, uint32_t>(in, at, 32 * half + lane);
    RawKey raw_key;
    RawDecay raw_decay;
    if (same(half == 0))
        raw_key = load_raw_key(in, at, lane);
    else
        raw_decay = load_raw_decay(in, at.request, at.head);
    if (same(at.slot < 0)) {
        *result = 0;
        return;
    }
    char* new_row = ahead<TOKEN_ROW>(at.tokens, at.filled);
    float2 first = {0, 0};
    if (same(half == 0)) {
        if (lane == 0)
            fetch_rows(&shared.arrived, shared.stored, at.state, 16 * ROW, shared.buffer, at.tokens, at.filled);
        uint2 raw_strongest;
        if (INT8) raw_strongest = reinterpret_cast<const uint2*>(at.strongest)[lane];
        Key probe = unit_key(raw_key, in.query_scale);
#if KDA
        float new_key[4];
        gate_channels(probe, new_key, at, in, in.marks[at.slot], lane);
#else
        const float(&new_key)[4] = probe.key;
#endif
        hand_over(shared, probe, lane);
        if (lane == 0) shared.gates.overlap = probe.overlap, shared.gates.unit = probe.unit;
        store_half(new_row, 1, lane, new_key);
        if constexpr (INT8) {  // the first stored row is in bfloat16
            const Four x(raw_strongest);
            for (int i = 0; i < 4; i++) first.x += x[i] * probe.query[i], first.y += x[i] * probe.key[i];
            first.x = sum(first.x) * in.query_scale, first.y = sum(first.y);
        }
    } else {
        share_gates(shared.gates, shared.token_weights, at, in, raw_decay, lane);
    }
    sync_pair();
    const Parts parts(shared.probe, lane);
    const Gates gates = shared.gates;
    wait(&shared.arrived);

    const float unit = slot & 1 ? gates.unit : in.query_scale * gates.unit;
    const float token_unit = MIXED ? (slot & 1 ? 1.f : in.query_scale) : unit;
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
        const float found = token_products(shared, parts, lane);
        if (slot < 2 && quad < PERIOD - 1)
            store_weights<TOKEN_SCALES>(shared.weights[quad + 16], shared.buffer + quad * TOKEN_ROW, lane,
                                        found * token_unit * shared.token_weights[quad]);
    }
    sync_pair();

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
    for (int i = 0; i < at.filled; i++) add_row(shared.buffer + i * TOKEN_ROW, shared.weights[16 + i]);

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
        if ((lane & 15) == 0) reinterpret_cast<uint16_t*>(new_row + TOKEN_SCALES)[group] = scale;
    } else {
        reinterpret_cast<uint32_t*>(new_row)[32 * half + lane] = to_bf16x2(write[0], write[1]);
    }
}

#if MIXED
// A state is `(n - shift) by_line by_key + left right^T`. So the scales of the channels go into query and key, those of
// the lines come last, and the shifts take one sum per query and key. The directions share a product with the tokens.
__device__ __forceinline__ void full_size(Full& shared, const Place& at, const Inputs& in) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, quad = lane >> 2, slot = lane & 3;
    const int line = 32 * warp + quad + 8 * slot;  // of this thread; its quad gets the products of its 4 lines
    const uint32_t raw_value = load_raw_value<1, uint16_t>(in, at, line);
    RawKey raw_key;
    RawDecay raw_decay;
    if (same(warp == 0))
        raw_key = load_raw_key(in, at, lane);
    else if (same(warp == 1))
        raw_decay = load_raw_decay(in, at.request, at.head);
    if (same(at.slot < 0)) {
        at.results[threadIdx.x] = 0;
        return;
    }
    char* new_row = ahead<TOKEN_ROW>(at.tokens, at.filled);
    if (same(warp == 0)) {
        if (lane == 0)
            fetch_full(&shared.arrived, shared.stored, at.state, at.strongest, shared.buffer, at.tokens, at.filled);
        const uint2 raw_by_key = reinterpret_cast<const uint2*>(at.strongest + BY_KEY - FIRST_PIECE)[lane];
        const uint32_t start = load<uint32_t>(at.strongest + SHIFT - FIRST_PIECE);
        Key probe = unit_key(raw_key, in.query_scale);
        float new_key[4];
        gate_channels(probe, new_key, at, in, in.marks[at.slot], lane);
        cut(shared.token_probe, 0, lane, probe.query, 1);
        cut(shared.token_probe, 2, lane, probe.key, 1);
        const Four by_key(raw_by_key);
        float most = 0, with_query = 0, with_key = 0;
        for (int i = 0; i < 4; i++) {
            const float shift = shift_of(start, 4 * lane + i);
            probe.query[i] *= by_key[i], probe.key[i] *= by_key[i];
            most = fmaxf(most, fmaxf(fabsf(probe.query[i]), fabsf(probe.key[i])));
            with_query += shift * probe.query[i], with_key += shift * probe.key[i];
        }
        most = fmaxf(largest(most), 1e-30f) * 1.000001f;
        const float per_unit = FIXED * inverse(most);
        cut(shared.probe, 0, lane, probe.query, per_unit);
        cut(shared.probe, 2, lane, probe.key, per_unit);
        with_query = sum(with_query) * in.query_scale, with_key = sum(with_key);
        if (lane == 0) {
            shared.gates.overlap = probe.overlap, shared.gates.unit = most * (1 / FIXED);
            shared.shifts = {with_query, with_key};
        }
        store_half(new_row, 1, lane, new_key);
    } else if (same(warp == 1)) {
        share_gates(shared.gates, shared.token_weights, at, in, raw_decay, lane);
    }
    __syncthreads();
    const Parts parts(shared.probe, lane);
    const Gates gates = shared.gates;
    const float token_unit = slot & 1 ? 1.f : in.query_scale, shift = slot & 1 ? shared.shifts.y : shared.shifts.x;
    wait(&shared.arrived);

    if (warp == 3) {
        const char* token = shared.buffer + min(quad, PERIOD - 2) * TOKEN_ROW + TOKEN_RIGHT;
        const char* direction = shared.stored + RIGHTS + min(quad, DIRECTIONS - 1) * 2 * DIM;
        const float2 found = products_bf16(PartsFor<false>(shared.token_probe, lane), lane, token, direction);
        if (slot < 2) {
            if (quad < PERIOD - 1)
                store_weights<TOKEN_SCALES>(shared.weights[quad], shared.buffer + quad * TOKEN_ROW, lane,
                                            found.x * token_unit * shared.token_weights[quad]);
            if (quad < DIRECTIONS)
                reinterpret_cast<float*>(&shared.direction_weights[quad])[slot] = found.y * token_unit;
        }
    }
    const float2 upper = products_lines(parts, lane, shared.stored, 32 * warp);
    const float2 lower = products_lines(parts, lane, shared.stored, 32 * warp + 16);
    // Each quad has the products of its 4 lines, one thread those with the query and one those with the key. Hand them
    // out, by way of this warp's part of the numbers, which are no longer needed.
    const float times = token_unit * gates.unit;
    float4(*handed)[2] = reinterpret_cast<float4(*)[2]>(shared.stored + warp * (DIM * DIM / WARPS));
    if (slot < 2)
        handed[quad][slot] = {upper.x * times - shift, upper.y * times - shift,  //
                              lower.x * times - shift, lower.y * times - shift};
    __syncthreads();
    const float by_line = low_bf16(load<uint16_t>(shared.stored + BY_LINE + 2 * line));
    float at_query = reinterpret_cast<const float*>(&handed[quad][0])[slot] * by_line;
    float at_key = reinterpret_cast<const float*>(&handed[quad][1])[slot] * by_line;
#pragma unroll
    for (int i = 0; i < DIRECTIONS; i++) {
        const float x = low_bf16(load<uint16_t>(shared.stored + LEFTS + 2 * DIM * i + 2 * line));
        at_query += x * shared.direction_weights[i].x, at_key += x * shared.direction_weights[i].y;
    }
#pragma unroll 1
    for (int i = 0; i < at.filled; i++) {
        const float2 weight = shared.weights[i][warp];
        const float x = load<int8_t>(shared.buffer + i * TOKEN_ROW + line);
        at_query += x * weight.x, at_key += x * weight.y;
    }

    // The delta rule S <- S + write key^T, with write = beta (value - S key); the decay is in query and key already.
    const float write = gates.beta * (low_bf16(raw_value) - at_key);
    at.results[line] = to_bf16x2(at_query + write * gates.overlap, 0);
    uint32_t number[1];
    const uint32_t scale = pack<1>(&write, number);
    new_row[line] = number[0];
    if (lane == 0) reinterpret_cast<uint16_t*>(new_row + TOKEN_SCALES)[warp] = scale;
}
#else
__device__ __forceinline__ void full_size(Full& shared, const Place& at, const Inputs& in) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, quad = lane >> 2, slot = lane & 3;
    // The line of this thread. The quad's 4 lines are those whose products its threads get.
    const int line = 32 * warp + (INT8 ? 2 * quad + (slot & 1 ? 16 : 0) + (slot >> 1)
                                       : quad + (slot & 1 ? 8 : 0) + (slot >> 1) * 16);
    const uint32_t raw_value = load_raw_value<1, uint16_t>(in, at, line);
    RawKey raw_key;
    RawDecay raw_decay;
    if (same(warp == 0))
        raw_key = load_raw_key(in, at, lane);
    else if (same(warp == 1))
        raw_decay = load_raw_decay(in, at.request, at.head);
    if (same(at.slot < 0)) {
        at.results[threadIdx.x] = 0;
        return;
    }
    char* new_row = ahead<TOKEN_ROW>(at.tokens, at.filled);
    if (same(warp == 0)) {
        if (lane == 0)
            fetch_rows(&shared.arrived, shared.stored, at.state, FULL_BYTES, shared.buffer, at.tokens, at.filled);
        Key probe = unit_key(raw_key, in.query_scale);
#if KDA
        float new_key[4];
        gate_channels(probe, new_key, at, in, in.marks[at.slot], lane);
#else
        const float(&new_key)[4] = probe.key;
#endif
        hand_over(shared, probe, lane);
        if (lane == 0) shared.gates.overlap = probe.overlap, shared.gates.unit = probe.unit;
        store_half(new_row, 1, lane, new_key);
    } else if (same(warp == 1)) {
        share_gates(shared.gates, shared.token_weights, at, in, raw_decay, lane);
    }
    __syncthreads();
    const Parts parts(shared.probe, lane);
    const Gates gates = shared.gates;
    wait(&shared.arrived);

    const float unit = slot & 1 ? gates.unit : in.query_scale * gates.unit;
    const float token_unit = MIXED ? (slot & 1 ? 1.f : in.query_scale) : unit;
    if (warp == 3 && at.filled) {
        const float found = token_products(shared, parts, lane);
        if (slot < 2 && quad < PERIOD - 1)
            store_weights<TOKEN_SCALES>(shared.weights[quad], shared.buffer + quad * TOKEN_ROW, lane,
                                        found * token_unit * shared.token_weights[quad]);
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
        const char* left = shared.buffer + i * TOKEN_ROW;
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
        if (lane == 0) reinterpret_cast<uint16_t*>(new_row + TOKEN_SCALES)[warp] = scale;
    } else {
        reinterpret_cast<uint16_t*>(new_row)[line] = to_bf16x2(write, 0);
    }
}
#endif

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
        Full full;
        Middle middle[WARPS / 2];
        Low low[WARPS];
    } shared;
    const Inputs in = {mixed, a, b, A_log, dt_bias, slots, position, requests, query_scale,
#if KDA
                       marks, gate_bound, least_log_gate
#endif
    };
    share_out(
        in, {pool, totals}, layer, out, [&](const Place& at) { full_size(shared.full, at, in); },
        [&](int i, const Place& at) { rank_16(shared.middle[i], at, in); },
        [&](int i, const Place& at, bool idle) { low_rank(shared.low[i], at, in, idle); });
}
