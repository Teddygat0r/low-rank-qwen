// Prototype, not used by the server: `TOKENS` (2 or 4) tokens per request and layer in one launch, as the check of
// guessed tokens needs. See docs/spec-dec.md; timed and tested by `verify_prototype.py`. The pieces come from `decode.cu`.
//
// Each state is read once. Let S be the state before the check, and write_t key_t^T what token t adds. The products of S
// with all queries and keys are taken at once, and then each token corrects those of the later ones:
//     S_t x = decay_t S_{t-1} x + write_t (key_t . x)
// so the tokens depend on each other only by way of the overlaps of their keys and queries.
//
// All `TOKENS` rows are appended at the request's own `position`. Undoing a guess means to leave `position` before it.
#include DECODE_CU

constexpr int T = TOKENS, PAIRS = T / 2, VECTORS = 2 * T;  // vector 2 t is the query of token t, 2 t + 1 its key
constexpr int KEPT = PERIOD > T ? PERIOD - T : 1;          // the most rows that a buffer holds before a check
static_assert((T == 2 || T == 4) && PERIOD >= T);

struct LowCheck {
    alignas(16) char stored[MAX_RANK * ROW];
    alignas(16) char buffer[KEPT * ROW];
    Probe probes[T];
    alignas(16) float weights[8 + KEPT][GROUPS][VECTORS];
    alignas(16) float first[8], sizes[8], overlaps[16];
    uint64_t arrived;
};

struct FullCheck {
    alignas(16) char stored[FULL_BYTES];
    alignas(16) char buffer[KEPT * ROW];
    Probe probes[T];
    alignas(16) float weights[KEPT][GROUPS][VECTORS];
    alignas(16) float sizes[8], overlaps[16];
    float decay[T], beta[T], stored_weight, unit;
    float token_weights[8];
    uint64_t arrived;
};

// Sums eight numbers over the warp at once. Lane i has the sum of `x[i % 8]`.
__device__ __forceinline__ float sum_eight(const float (&x)[8], int lane) {
    float a[4], b[2];
#pragma unroll
    for (int i = 0; i < 4; i++)
        a[i] = (lane & 4 ? x[i + 4] : x[i]) + __shfl_xor_sync(0xffffffffu, lane & 4 ? x[i] : x[i + 4], 4);
#pragma unroll
    for (int i = 0; i < 2; i++)
        b[i] = (lane & 2 ? a[i + 2] : a[i]) + __shfl_xor_sync(0xffffffffu, lane & 2 ? a[i] : a[i + 2], 2);
    float c = (lane & 1 ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, lane & 1 ? b[0] : b[1], 1);
    c += __shfl_xor_sync(0xffffffffu, c, 8);
    return c + __shfl_xor_sync(0xffffffffu, c, 16);
}

// Where the overlaps are, for s <= t (with the query of token t) and s < t (with its key).
__device__ constexpr int with_query(int s, int t) { return t * (t + 1) / 2 + s; }
__device__ constexpr int with_key(int s, int t) { return 10 + t * (t - 1) / 2 + s; }

struct Spot {
    int request, head, rank, slot, filled;
    const uint16_t* row;
    uint16_t* results;
    const char *state, *strongest;
    char* tokens;
    float* totals;

    __device__ __forceinline__ Spot(const Inputs& in, const Pool& pool, const Layer& layer, uint16_t* out, int first,
                                    int count, uint32_t inverse, uint32_t job) {
        request = (uint64_t(job) * inverse) >> 31;
        const Member member = layer.members[first + job - request * count];
        head = member.head, rank = member.rank;
        slot = in.slots[request], filled = slot < 0 ? 0 : in.position[slot];
        row = in.mixed + int64_t(request) * T * (2 * KEY_HEADS + HEADS) * DIM;
        results = out + (request * T * HEADS + head) * DIM;
        const int64_t shift = slot * layer.slot_rows;
        state = pool.rows + (member.first_row + shift) * ROW;
        strongest = pool.rows + (layer.strongest_row + shift + head) * ROW;
        tokens = pool.rows + (layer.buffer_row + shift + head * PERIOD) * ROW;
        totals = pool.totals + (slot * HEADS + head) * PERIOD;
    }
    __device__ __forceinline__ const uint16_t* row_of(int t) const { return row + t * (2 * KEY_HEADS + HEADS) * DIM; }
    __device__ __forceinline__ uint16_t* results_of(int t) const { return results + t * HEADS * DIM; }
    __device__ __forceinline__ char* new_row(int t) const { return tokens + (filled + t) * ROW; }
};

struct Vectors {
    float x[VECTORS][4];  // of unit length, the queries still to be scaled
    float per_unit, unit;
};

// Loads and normalises all queries and keys, and stores their overlaps.
__device__ __forceinline__ Vectors load_vectors(float (&sizes)[8], float (&overlaps)[16], const Spot& at, int lane,
                                                float query_scale) {
    const int key_head = at.head / (HEADS / KEY_HEADS);
    Vectors result;
    float squares[8] = {};
#pragma unroll
    for (int v = 0; v < VECTORS; v++) {
        const uint2* from = reinterpret_cast<const uint2*>(at.row_of(v / 2) + (v % 2 * KEY_HEADS + key_head) * DIM);
        const Four numbers(from[lane]);
#pragma unroll
        for (int i = 0; i < 4; i++) result.x[v][i] = numbers[i], squares[v] += numbers[i] * numbers[i];
    }
    const float size = inverse_root(sum_eight(squares, lane) + 1e-6f);
    if (lane < 8) sizes[lane] = size;
    __syncwarp();
    float most = 0;
#pragma unroll
    for (int v = 0; v < VECTORS; v++) {
        const float times = sizes[v];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            result.x[v][i] *= times;
            if (INT8) most = fmaxf(most, fabsf(result.x[v][i]));
        }
    }
    float products[2][8] = {};
#pragma unroll
    for (int t = 0; t < T; t++)
#pragma unroll
        for (int s = 0; s <= t; s++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float key = result.x[2 * s + 1][i];
                products[with_query(s, t) / 8][with_query(s, t) % 8] += key * result.x[2 * t][i];
                if (s < t) products[with_key(s, t) / 8][with_key(s, t) % 8] += key * result.x[2 * t + 1][i];
            }
#pragma unroll
    for (int half = 0; half < 2; half++) {
        const float overlap = sum_eight(products[half], lane);
        if (lane < 8) overlaps[8 * half + lane] = overlap * (8 * half + lane < 10 ? query_scale : 1.f);
    }
    result.per_unit = result.unit = 1;
    if (INT8) {
        most = fmaxf(largest(most), 1e-6f) * 1.000001f;
        result.per_unit = FIXED * inverse(most), result.unit = most * (1 / FIXED);
    }
    return result;
}

// Rows of `right` times the vectors of two tokens: lane % 4 is the query and key of the first, then of the second.
__device__ __forceinline__ float2 check_products(const Parts& parts, int lane, const char* a, const char* b,
                                                 int last_a = 7) {
    const int quad = lane >> 2, last = KEPT - 1;
    if constexpr (INT8) {
        return products_int8(parts, lane, a + HALF, b + HALF, load<uint2>(a + min(quad, last_a) * ROW + SCALES + 8),
                             load<uint2>(b + min(quad, last) * ROW + SCALES + 8), last);
    } else {
        return products_bf16(parts, lane, a + min(quad, last_a) * ROW + HALF, b + min(quad, last) * ROW + HALF);
    }
}

__device__ __forceinline__ void store_weight(float (&weights)[GROUPS][VECTORS], const char* row, int vector, float x) {
    if constexpr (INT8) {
        const Four scales(load<uint2>(row + SCALES));
#pragma unroll
        for (int i = 0; i < GROUPS; i++) weights[i][vector] = x * scales[i];
    } else {
        weights[0][vector] = x;
    }
}

__device__ __forceinline__ void check_low_rank(LowCheck& shared, const Spot& at, const Inputs& in, bool idle) {
    const int lane = threadIdx.x & 31, quad = lane >> 2;
    const bool absent = idle || at.slot < 0;
    if (lane == 0 && !absent)
        fetch_rows(&shared.arrived, shared.stored, at.state, at.rank * ROW, shared.buffer, at.tokens, at.filled);
    const Vectors probe = load_vectors(shared.sizes, shared.overlaps, at, lane, in.query_scale);
    const float total = quad < at.filled && !absent ? at.totals[quad] : EMPTY;
    const float before = total_before(total);
    if (absent) {
        if (!idle)
            for (int t = 0; t < T; t++) reinterpret_cast<uint2*>(at.results_of(t))[lane] = {0, 0};
        return;
    }
    uint2 raw_strongest, raw_value[T];
    if (INT8) raw_strongest = reinterpret_cast<const uint2*>(at.strongest)[lane];
    float decay[T], beta[T], sum_of_logarithms = 0;
#pragma unroll
    for (int t = 0; t < T; t++) {
        raw_value[t] = reinterpret_cast<const uint2*>(at.row_of(t) + (2 * KEY_HEADS + at.head) * DIM)[lane];
        const Decay gate = load_decay(in, at.request * T + t, at.head);
        decay[t] = gate.decay, beta[t] = gate.beta;
        sum_of_logarithms += fmaxf(gate.logarithm, -69.0775528f);
        if (lane == 0) at.totals[at.filled + t] = before + sum_of_logarithms;
        cut(shared.probes[t], 0, lane, probe.x[2 * t], probe.per_unit);
        cut(shared.probes[t], 2, lane, probe.x[2 * t + 1], probe.per_unit);
    }
    const float stored_weight = fast_exp(before), token_weight = fast_exp(before - total);
    __syncwarp();
#pragma unroll
    for (int t = 0; t < T; t++) store_half(at.new_row(t), 1, lane, probe.x[2 * t + 1]);

    wait(&shared.arrived);
    const float unit = lane & 1 ? 1.f : in.query_scale;
#pragma unroll
    for (int pair = 0; pair < PAIRS; pair++) {
        const Parts parts(shared.probes[2 * pair + (lane >> 4)], lane & 15);
        const float2 found = check_products(parts, lane, shared.stored, shared.buffer);
        const int vector = 4 * pair + (lane & 3);
        store_weight(shared.weights[quad], shared.stored + quad * ROW, vector, found.x * unit * probe.unit * stored_weight);
        if (quad < KEPT)
            store_weight(shared.weights[8 + quad], shared.buffer + quad * ROW, vector,
                         found.y * unit * probe.unit * token_weight);
    }
    if constexpr (INT8) {  // the first stored row is in bfloat16
        const Four x(raw_strongest);
        float products[8] = {};
#pragma unroll
        for (int v = 0; v < VECTORS; v++)
#pragma unroll
            for (int i = 0; i < 4; i++) products[v] += x[i] * probe.x[v][i];
        const float mine = sum_eight(products, lane);
        if (lane < 8) shared.first[lane] = mine * unit * stored_weight;
    }
    __syncwarp();

    float at_vector[VECTORS][4] = {};
    auto add_row = [&](const char* left, const float (*weights)[VECTORS]) {
        const float* weight = weights[INT8 ? lane >> 3 : 0];
        float n[4];
        if constexpr (INT8) {
            const uint32_t x = load<uint32_t>(left + 4 * lane);
            n[0] = signed_byte<0>(x), n[1] = signed_byte<1>(x), n[2] = signed_byte<2>(x), n[3] = float(int32_t(x) >> 24);
        } else {
            const Four x(load<uint2>(left + 8 * lane));
#pragma unroll
            for (int i = 0; i < 4; i++) n[i] = x[i];
        }
#pragma unroll
        for (int v = 0; v < VECTORS; v++) {
            const float w = weight[v];
#pragma unroll
            for (int i = 0; i < 4; i++) at_vector[v][i] += n[i] * w;
        }
    };
    if constexpr (INT8) {
        const Four n(load<uint2>(shared.stored + 8 * lane));
#pragma unroll
        for (int v = 0; v < VECTORS; v++)
#pragma unroll
            for (int i = 0; i < 4; i++) at_vector[v][i] = n[i] * shared.first[v];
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

#pragma unroll
    for (int t = 0; t < T; t++) {
        const Four value(raw_value[t]);
        float write[4], result[4];
        const float overlap = shared.overlaps[with_query(t, t)];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            write[i] = beta[t] * (value[i] - decay[t] * at_vector[2 * t + 1][i]);
            result[i] = decay[t] * at_vector[2 * t][i] + write[i] * overlap;
        }
#pragma unroll
        for (int later = t + 1; later < T; later++) {
            const float query = shared.overlaps[with_query(t, later)], key = shared.overlaps[with_key(t, later)];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                at_vector[2 * later][i] = decay[t] * at_vector[2 * later][i] + write[i] * query;
                at_vector[2 * later + 1][i] = decay[t] * at_vector[2 * later + 1][i] + write[i] * key;
            }
        }
        reinterpret_cast<uint2*>(at.results_of(t))[lane] = {to_bf16x2(result[0], result[1]),
                                                            to_bf16x2(result[2], result[3])};
        store_half(at.new_row(t), 0, lane, write);
    }
}

__device__ __forceinline__ void check_full_size(FullCheck& shared, const Spot& at, const Inputs& in) {
    if (at.slot < 0) {
        for (int t = 0; t < T; t++) at.results_of(t)[threadIdx.x] = 0;
        return;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, quad = lane >> 2, slot = lane & 3;
    const int line = 32 * warp + (INT8 ? 2 * quad + (slot & 1 ? 16 : 0) + (slot >> 1)
                                       : quad + (slot & 1 ? 8 : 0) + (slot >> 1) * 16);
    uint32_t raw_value[T];
#pragma unroll
    for (int t = 0; t < T; t++) raw_value[t] = at.row_of(t)[(2 * KEY_HEADS + at.head) * DIM + line];
    if (warp == 0) {
        if (lane == 0)
            fetch_rows(&shared.arrived, shared.stored, at.state, FULL_BYTES, shared.buffer, at.tokens, at.filled);
        const Vectors probe = load_vectors(shared.sizes, shared.overlaps, at, lane, in.query_scale);
        if (lane == 0) shared.unit = probe.unit;
#pragma unroll
        for (int t = 0; t < T; t++) {
            cut(shared.probes[t], 0, lane, probe.x[2 * t], probe.per_unit);
            cut(shared.probes[t], 2, lane, probe.x[2 * t + 1], probe.per_unit);
            store_half(at.new_row(t), 1, lane, probe.x[2 * t + 1]);
        }
    } else if (warp == 1) {
        const float total = quad < at.filled ? at.totals[quad] : EMPTY;
        const float before = total_before(total);
        if (slot == 0) shared.token_weights[quad] = fast_exp(before - total);
        if (lane == 0) shared.stored_weight = fast_exp(before);
        float sum_of_logarithms = 0;
#pragma unroll
        for (int t = 0; t < T; t++) {
            const Decay gate = load_decay(in, at.request * T + t, at.head);
            sum_of_logarithms += fmaxf(gate.logarithm, -69.0775528f);
            if (lane == 0) {
                shared.decay[t] = gate.decay, shared.beta[t] = gate.beta;
                at.totals[at.filled + t] = before + sum_of_logarithms;
            }
        }
    }
    __syncthreads();
    wait(&shared.arrived);
    const float unit = slot & 1 ? shared.unit : in.query_scale * shared.unit;
    const float times = unit * shared.stored_weight;
    float2 found[PAIRS][2];
#pragma unroll
    for (int pair = 0; pair < PAIRS; pair++) {
        const Parts parts(shared.probes[2 * pair + (lane >> 4)], lane & 15);
        if (warp == 3 && at.filled) {
            const float2 product = check_products(parts, lane, shared.buffer, shared.buffer, KEPT - 1);
            if (quad < KEPT)
                store_weight(shared.weights[quad], shared.buffer + quad * ROW, 4 * pair + slot,
                             product.y * unit * shared.token_weights[quad]);
        }
#pragma unroll
        for (int half = 0; half < 2; half++) {
            if constexpr (INT8) {  // two lines per row
                const char *rows = shared.stored + 16 * warp * ROW, *own = rows + quad * ROW + SCALES + 8 * half;
                found[pair][half] = products_int8(parts, lane, rows + half * HALF, rows + 8 * ROW + half * HALF,
                                                  load<uint2>(own), load<uint2>(own + 8 * ROW));
            } else {
                const char* own = shared.stored + (32 * warp + 16 * half + quad) * HALF;
                found[pair][half] = products_bf16(parts, lane, own, own + 8 * HALF);
            }
        }
    }
    // Each thread has one vector times the quad's 4 lines, and needs its own line times all vectors.
    float4(*handed)[8][4] = reinterpret_cast<float4(*)[8][4]>(shared.stored + warp * (FULL_BYTES / WARPS));
#pragma unroll
    for (int pair = 0; pair < PAIRS; pair++)
        handed[pair][quad][slot] = {found[pair][0].x * times, found[pair][0].y * times, found[pair][1].x * times,
                                    found[pair][1].y * times};
    if (at.filled)
        __syncthreads();
    else
        __syncwarp();
    float at_vector[VECTORS];
#pragma unroll
    for (int v = 0; v < VECTORS; v++) at_vector[v] = reinterpret_cast<const float*>(&handed[v / 4][quad][v % 4])[slot];
#pragma unroll 1
    for (int i = 0; i < at.filled; i++) {
        const char* left = shared.buffer + i * ROW;
        const float x = INT8 ? float(load<int8_t>(left + line)) : low_bf16(load<uint16_t>(left + 2 * line));
        const float* weight = shared.weights[i][INT8 ? warp : 0];
#pragma unroll
        for (int v = 0; v < VECTORS; v++) at_vector[v] += x * weight[v];
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        const float decay = shared.decay[t];
        const float write = shared.beta[t] * (low_bf16(raw_value[t]) - decay * at_vector[2 * t + 1]);
        at.results_of(t)[line] =
            to_bf16x2(decay * at_vector[2 * t] + write * shared.overlaps[with_query(t, t)], 0);
#pragma unroll
        for (int later = t + 1; later < T; later++) {
            at_vector[2 * later] = decay * at_vector[2 * later] + write * shared.overlaps[with_query(t, later)];
            at_vector[2 * later + 1] = decay * at_vector[2 * later + 1] + write * shared.overlaps[with_key(t, later)];
        }
        if constexpr (INT8) {
            uint32_t number[1];
            const uint32_t scale = pack<1>(&write, number);
            at.new_row(t)[line] = number[0];
            if (lane == 0) reinterpret_cast<uint16_t*>(at.new_row(t) + SCALES)[warp] = scale;
        } else {
            reinterpret_cast<uint16_t*>(at.new_row(t))[line] = to_bf16x2(write, 0);
        }
    }
}

// As `decode`, but `mixed`, `a`, `b` and `out` have `TOKENS` rows per request, and `position` one entry per slot.
extern "C" __global__ void verify(const uint16_t* __restrict__ mixed, const uint16_t* __restrict__ a,
                                  const uint16_t* __restrict__ b, const float* __restrict__ A_log,
                                  const Bias* __restrict__ dt_bias, uint16_t* __restrict__ out, char* __restrict__ pool,
                                  float* __restrict__ totals, const int* __restrict__ slots,
                                  const int* __restrict__ position, float query_scale, int requests,
                                  const Layer layer) {
    __shared__ union {
        LowCheck low[WARPS];
        FullCheck full;
    } shared;
    const Inputs in = {mixed, a, b, A_log, dt_bias, slots, position, requests, query_scale};
    const int full_groups = requests * layer.full;
    if (blockIdx.x < full_groups) {
        check_full_size(shared.full, Spot(in, {pool, totals}, layer, out, 0, layer.full, layer.full_inverse, blockIdx.x), in);
    } else {
        const int warp = threadIdx.x >> 5, job = (blockIdx.x - full_groups) * WARPS + warp;
        const bool idle = job >= requests * layer.low;
        const Spot at(in, {pool, totals}, layer, out, layer.full, layer.low, layer.low_inverse, idle ? 0 : job);
        check_low_rank(shared.low[warp], at, in, idle);
    }
}
