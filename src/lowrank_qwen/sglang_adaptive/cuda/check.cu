// `TOKENS` (2 or 4) tokens per request for the states of a layer in one launch, as the check of guessed tokens needs it
// (`guessing.py`). Built like `decode.cu`, for the reasons given there.
//
// Each state is read once. The products of the state S before the check with all queries and keys are taken at once,
// and then each token corrects those of the later ones:
//     S_t x = decay_t S_{t-1} x + write_t (key_t . x)
// So the tokens depend on each other only by way of the overlaps of their keys and queries.
//
// All `TOKENS` rows are appended from the request's own fill level on. Taking a guess back means to leave that level
// before its row.
#include "state.h"

constexpr int PAIRS = T / 2, VECTORS = 2 * T;  // vector 2 t is the query of token t, 2 t + 1 its key
static_assert((T == 2 || T == 4) && PERIOD >= T);

// What the tokens bring, apart from their vectors.
struct Gates {
    float decay[T], beta[T], stored_weight, unit;  // `unit`: see `Vectors`
    float token_weights[8];                        // of the rows in the buffer
};

template <int STORED_BYTES, int ROWS> struct Shared {  // `ROWS`: how many rows of `left` need weights
    alignas(16) char stored[STORED_BYTES];
    alignas(16) char buffer[KEPT * ROW];
    Probe probes[T];
    alignas(16) float weights[ROWS][GROUPS][VECTORS];  // what a row counts for a vector: stored rows first, then tokens
    alignas(16) float first[8], sizes[8], overlaps[16];  // `first`: weights of the row in bfloat16 (int8)
    alignas(16) Gates gates;
    uint64_t arrived;
};
using Low = Shared<MAX_RANK * ROW, MAX_RANK + KEPT>;
using Middle = Shared<16 * ROW, 16 + KEPT>;  // rank 16
using Full = Shared<FULL_BYTES, KEPT>;

// ---- queries and keys ----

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

struct Vectors {
    float x[VECTORS][4];   // of unit length, the queries still to be scaled
    float per_unit, unit;  // what `cut` multiplies by to use its whole range, and the inverse
};

// Loads and normalises all queries and keys, and stores their overlaps.
template <class S>
__device__ __forceinline__ Vectors load_vectors(S& shared, const Place& at, int lane, float query_scale) {
    const int key_head = at.head / (HEADS / KEY_HEADS);
    Vectors result;
    float squares[8] = {};
#pragma unroll
    for (int v = 0; v < VECTORS; v++) {
        const int first = v / 2 * NUMBERS + (v % 2 * KEY_HEADS + key_head) * DIM;
        const uint2* from = reinterpret_cast<const uint2*>(at.row + first);
        const Four numbers(from[lane]);
#pragma unroll
        for (int i = 0; i < 4; i++) result.x[v][i] = numbers[i], squares[v] += numbers[i] * numbers[i];
    }
    const float size = inverse_root(sum_eight(squares, lane) + 1e-6f);
    if (lane < 8) shared.sizes[lane] = size;
    __syncwarp();
    float most = 0;
#pragma unroll
    for (int v = 0; v < VECTORS; v++) {
        const float times = shared.sizes[v];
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
        if (lane < 8) shared.overlaps[8 * half + lane] = overlap * (8 * half + lane < 10 ? query_scale : 1.f);
    }
    result.per_unit = result.unit = 1;
    if (INT8) {
        most = fmaxf(largest(most), 1e-6f) * 1.000001f;
        result.per_unit = FIXED * inverse(most), result.unit = most * (1 / FIXED);
    }
    return result;
}

// Stores the parts of the vectors for the tensor cores, and the keys in the new rows.
template <class S>
__device__ __forceinline__ void store_vectors(S& shared, const Place& at, int lane, const Vectors& vectors) {
#pragma unroll
    for (int t = 0; t < T; t++) {
        cut(shared.probes[t], 0, lane, vectors.x[2 * t], vectors.per_unit);
        cut(shared.probes[t], 2, lane, vectors.x[2 * t + 1], vectors.per_unit);
        store_half(at.tokens + (at.filled + t) * ROW, 1, lane, vectors.x[2 * t + 1]);
    }
}

// The first stored row, which is in bfloat16 (int8), times all vectors. The queries are not scaled yet.
__device__ __forceinline__ float first_products(uint2 row, const Vectors& vectors, int lane) {
    const Four x(row);
    float products[8] = {};
#pragma unroll
    for (int v = 0; v < VECTORS; v++)
#pragma unroll
        for (int i = 0; i < 4; i++) products[v] += x[i] * vectors.x[v][i];
    return sum_eight(products, lane);
}

// ---- the weights of rows ----

// This thread's part of the vectors of tokens 2 pair and 2 pair + 1: lane % 4 is the query and key of the first, then
// of the second.
__device__ __forceinline__ Parts load_parts(const Probe (&probes)[T], int pair, int lane) {
    return Parts(probes[2 * pair + (lane >> 4)], lane & 15);
}

// `right` of 8 stored rows and of the tokens in the buffer times two vectors each.
__device__ __forceinline__ float2 row_products(const Parts& parts, int lane, const char* stored, const char* buffer) {
    const char *a = stored + (lane >> 2) * ROW, *b = buffer + min(lane >> 2, KEPT - 1) * ROW;
    if constexpr (INT8) {
        return products_int8(parts, lane, stored + HALF, buffer + HALF, load<uint2>(a + SCALES + 8),
                             load<uint2>(b + SCALES + 8), KEPT - 1);
    } else {
        return products_bf16(parts, lane, a + HALF, b + HALF);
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

// ---- a thread's `N` numbers of `left`, from place `line` on ----

template <int N> struct Products {
    float x[VECTORS][N] = {};  // of the state with all vectors

    __device__ __forceinline__ void add(const float (&n)[N], const float (&weights)[VECTORS]) {
#pragma unroll
        for (int v = 0; v < VECTORS; v++) {
            const float weight = weights[v];
#pragma unroll
            for (int i = 0; i < N; i++) x[v][i] += n[i] * weight;
        }
    }

    __device__ __forceinline__ void add_row(const char* left, int line, const float (&weights)[GROUPS][VECTORS]) {
        float n[N];
        if constexpr (N == 1) {
            n[0] = INT8 ? float(load<int8_t>(left + line)) : low_bf16(load<uint16_t>(left + 2 * line));
        } else if constexpr (INT8) {
            const uint32_t x = N == 4 ? load<uint32_t>(left + line) : load<uint16_t>(left + line);
            n[0] = signed_byte<0>(x), n[1] = signed_byte<1>(x);
            if constexpr (N == 4) n[2] = signed_byte<2>(x), n[3] = float(int32_t(x) >> 24);
        } else {
            read_bf16(left, line, n);
        }
        add(n, weights[INT8 ? line >> 5 : 0]);
    }

    __device__ __forceinline__ static void read_bf16(const char* left, int line, float (&n)[N]) {
#pragma unroll
        for (int i = 0; i < N; i += 2) {
            const uint32_t x = load<uint32_t>(left + 2 * (line + i));
            n[i] = low_bf16(x), n[i + 1] = high_bf16(x);
        }
    }
};

template <int N> __device__ __forceinline__ void store_bf16(uint16_t* to, const float (&x)[N]) {
    if constexpr (N == 1)
        *to = to_bf16x2(x[0], 0);
    else if constexpr (N == 2)
        *reinterpret_cast<uint32_t*>(to) = to_bf16x2(x[0], x[1]);
    else
        *reinterpret_cast<uint2*>(to) = {to_bf16x2(x[0], x[1]), to_bf16x2(x[2], x[3])};
}

template <int N> __device__ __forceinline__ void store_left(char* row, int line, const float (&x)[N]) {
    if constexpr (INT8) {
        uint32_t n[N];
        const uint32_t scale = pack<N>(x, n);
        if constexpr (N == 1) {
            row[line] = n[0];
        } else {
            const uint32_t low = __byte_perm(n[0], n[1], 0x0040);
            if constexpr (N == 2)
                *reinterpret_cast<uint16_t*>(row + line) = low;
            else
                *reinterpret_cast<uint32_t*>(row + line) = __byte_perm(low, __byte_perm(n[2], n[3], 0x0040), 0x5410);
        }
        if (line % 32 == 0) reinterpret_cast<uint16_t*>(row + SCALES)[line >> 5] = scale;
    } else {
        store_bf16(reinterpret_cast<uint16_t*>(row) + line, x);
    }
}

// The values of all tokens, two numbers per register until they are needed.
template <int N> struct Values {
    uint32_t packed[T][(N + 1) / 2];

    __device__ __forceinline__ Values(const Place& at, int line) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const uint16_t* from = at.row + t * NUMBERS + (2 * KEY_HEADS + at.head) * DIM + line;
            if constexpr (N == 1) packed[t][0] = *from;
            if constexpr (N == 2) packed[t][0] = load<uint32_t>(from);
            if constexpr (N == 4) *reinterpret_cast<uint2*>(packed[t]) = load<uint2>(from);
        }
    }
    __device__ __forceinline__ float get(int t, int i) const {
        return i % 2 ? high_bf16(packed[t][i / 2]) : low_bf16(packed[t][i / 2]);
    }
};

// The delta rule S <- decay S + write key^T, with write = beta (value - decay S key), token by token. Stores the
// outputs and the new rows.
template <int N>
__device__ __forceinline__ void take_tokens(Products<N>& state, const Values<N>& values, const float (&decay)[T],
                                            const float (&beta)[T], const float (&overlaps)[16], const Place& at,
                                            int line) {
#pragma unroll
    for (int t = 0; t < T; t++) {
        float write[N], result[N];
        const float overlap = overlaps[with_query(t, t)];
#pragma unroll
        for (int i = 0; i < N; i++) {
            write[i] = beta[t] * (values.get(t, i) - decay[t] * state.x[2 * t + 1][i]);
            result[i] = decay[t] * state.x[2 * t][i] + write[i] * overlap;
        }
#pragma unroll
        for (int later = t + 1; later < T; later++) {
            const float query = overlaps[with_query(t, later)], key = overlaps[with_key(t, later)];
#pragma unroll
            for (int i = 0; i < N; i++) {
                state.x[2 * later][i] = decay[t] * state.x[2 * later][i] + write[i] * query;
                state.x[2 * later + 1][i] = decay[t] * state.x[2 * later + 1][i] + write[i] * key;
            }
        }
        store_bf16(at.results + t * HEADS * DIM + line, result);
        store_left(at.tokens + (at.filled + t) * ROW, line, write);
    }
}

// ---- the kinds of states ----

// Decays and write strengths, and what the rows in the buffer and the stored ones count. Also stores the new `totals`.
// `total`: this thread's, `before`: the smallest of the warp.
__device__ __forceinline__ Gates load_gates(const Place& at, const Inputs& in, int lane, float total, float before,
                                            float& mine) {
    Gates gates;
    float sum_of_logarithms = 0;
#pragma unroll
    for (int t = 0; t < T; t++) {
        const Decay gate = load_decay(in, at.request * T + t, at.head);
        gates.decay[t] = gate.decay, gates.beta[t] = gate.beta;
        sum_of_logarithms += fmaxf(gate.logarithm, -69.0775528f);  // the decay is at least 1e-30
        if (lane == 0) at.totals[at.filled + t] = before + sum_of_logarithms;
    }
    gates.stored_weight = fast_exp(before), mine = fast_exp(before - total);
    return gates;
}

// For two warps or more: hands them over in shared memory.
__device__ __forceinline__ void share_gates(Gates& shared, const Place& at, const Inputs& in, int lane) {
    const float total = lane >> 2 < at.filled ? at.totals[lane >> 2] : EMPTY;
    float mine;
    const Gates gates = load_gates(at, in, lane, total, total_before(total), mine);
    if ((lane & 3) == 0) shared.token_weights[lane >> 2] = mine;
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T; t++) shared.decay[t] = gates.decay[t], shared.beta[t] = gates.beta[t];
        shared.stored_weight = gates.stored_weight;
    }
}

// Zeros for a request that is not there. `line`: see `store_bf16`.
template <int N> __device__ __forceinline__ void store_zeros(const Place& at, int line) {
    const float zeros[N] = {};
#pragma unroll
    for (int t = 0; t < T; t++) store_bf16(at.results + t * HEADS * DIM + line, zeros);
}

__device__ __forceinline__ void low_rank(Low& shared, const Place& at, const Inputs& in, bool idle, bool present) {
    const int lane = threadIdx.x & 31, quad = lane >> 2;
    if (lane == 0 && present)
        fetch_rows(&shared.arrived, shared.stored, at.state, at.rank * ROW, shared.buffer, at.tokens, at.filled);
    // Before the first return, or the compiler makes sure at every shuffle that the threads are still together.
    const Vectors probe = load_vectors(shared, at, lane, in.query_scale);
    const float total = present && quad < at.filled ? at.totals[quad] : EMPTY;
    const float before = total_before(total);
    if (!present) {
        if (!idle) store_zeros<4>(at, 4 * lane);
        return;
    }
    const Values<4> values(at, 4 * lane);
    float token_weight;
    const Gates gates = load_gates(at, in, lane, total, before, token_weight);
    store_vectors(shared, at, lane, probe);
    const float unit = lane & 1 ? 1.f : in.query_scale;
    if constexpr (INT8) {  // before the wait, so that no registers hold the vectors from then on
        const float mine = first_products(reinterpret_cast<const uint2*>(at.strongest)[lane], probe, lane);
        if (lane < 8) shared.first[lane] = mine * unit * gates.stored_weight;
    }
    __syncwarp();

    wait(&shared.arrived);
#pragma unroll
    for (int pair = 0; pair < PAIRS; pair++) {
        const float2 found = row_products(load_parts(shared.probes, pair, lane), lane, shared.stored, shared.buffer);
        const int vector = 4 * pair + (lane & 3);
        store_weight(shared.weights[quad], shared.stored + quad * ROW, vector,
                     found.x * unit * probe.unit * gates.stored_weight);
        if (quad < KEPT)
            store_weight(shared.weights[MAX_RANK + quad], shared.buffer + quad * ROW, vector,
                         found.y * unit * probe.unit * token_weight);
    }
    __syncwarp();

    Products<4> state;
    if constexpr (INT8) {
        float n[4];
        Products<4>::read_bf16(shared.stored, 4 * lane, n);
        state.add(n, reinterpret_cast<const float(&)[VECTORS]>(shared.first));
    } else {
        state.add_row(shared.stored, 4 * lane, shared.weights[0]);
    }
#pragma unroll
    for (int i = 1; i < 4; i++) state.add_row(shared.stored + i * ROW, 4 * lane, shared.weights[i]);
    if (at.rank > 4) {
#pragma unroll
        for (int i = 4; i < 8; i++) state.add_row(shared.stored + i * ROW, 4 * lane, shared.weights[i]);
    }
#pragma unroll 1
    for (int i = 0; i < at.filled; i++) state.add_row(shared.buffer + i * ROW, 4 * lane, shared.weights[MAX_RANK + i]);
    take_tokens(state, values, gates.decay, gates.beta, shared.overlaps, at, 4 * lane);
}

// A state of rank 16 on two warps, side by side with another one. The first warp multiplies the stored rows by the
// vectors, the second the tokens in the buffer. Then each makes half of the numbers.
__device__ __forceinline__ void rank_16(Middle& shared, const Place& at, const Inputs& in, bool idle, bool present) {
    const int half = (threadIdx.x >> 5) & 1, lane = threadIdx.x & 31, quad = lane >> 2;
    const int line = 2 * (32 * half + lane);
    if (idle) return;  // the other state does not wait for threads that have returned
    if (!present) return store_zeros<2>(at, line);
    const Values<2> values(at, line);
    if (half == 0) {
        if (lane == 0)
            fetch_rows(&shared.arrived, shared.stored, at.state, 16 * ROW, shared.buffer, at.tokens, at.filled);
        uint2 raw_strongest;
        if (INT8) raw_strongest = reinterpret_cast<const uint2*>(at.strongest)[lane];
        const Vectors probe = load_vectors(shared, at, lane, in.query_scale);
        store_vectors(shared, at, lane, probe);
        if (lane == 0) shared.gates.unit = probe.unit;
        if constexpr (INT8) {
            const float mine = first_products(raw_strongest, probe, lane);
            if (lane < 8) shared.first[lane] = lane & 1 ? mine : mine * in.query_scale;
        }
    } else {
        share_gates(shared.gates, at, in, lane);
    }
    __syncthreads();
    const float stored_weight = shared.gates.stored_weight;
    const float unit = lane & 1 ? shared.gates.unit : in.query_scale * shared.gates.unit;
    wait(&shared.arrived);

    if (half == 0 || at.filled) {
#pragma unroll
        for (int pair = 0; pair < PAIRS; pair++) {
            const Parts parts = load_parts(shared.probes, pair, lane);
            const int vector = 4 * pair + (lane & 3);
            if (half == 0) {
                const char *own = shared.stored + quad * ROW, *own_8 = own + 8 * ROW;
                float2 found;
                if constexpr (INT8)
                    found = products_int8(parts, lane, shared.stored + HALF, shared.stored + 8 * ROW + HALF,
                                          load<uint2>(own + SCALES + 8), load<uint2>(own_8 + SCALES + 8));
                else
                    found = products_bf16(parts, lane, own + HALF, own_8 + HALF);
                store_weight(shared.weights[quad], own, vector, found.x * unit * stored_weight);
                store_weight(shared.weights[quad + 8], own_8, vector, found.y * unit * stored_weight);
            } else {
                const float2 found = row_products(parts, lane, shared.stored, shared.buffer);  // only the tokens matter
                if (quad < KEPT)
                    store_weight(shared.weights[quad + 16], shared.buffer + quad * ROW, vector,
                                 found.y * unit * shared.gates.token_weights[quad]);
            }
        }
    }
    __syncthreads();

    Products<2> state;
    if constexpr (INT8) {
        float n[2];
        Products<2>::read_bf16(shared.stored, line, n);
        n[0] *= stored_weight, n[1] *= stored_weight;
        state.add(n, reinterpret_cast<const float(&)[VECTORS]>(shared.first));
    } else {
        state.add_row(shared.stored, line, shared.weights[0]);
    }
#pragma unroll
    for (int i = 1; i < 16; i++) state.add_row(shared.stored + i * ROW, line, shared.weights[i]);
#pragma unroll 1
    for (int i = 0; i < at.filled; i++) state.add_row(shared.buffer + i * ROW, line, shared.weights[16 + i]);
    take_tokens(state, values, shared.gates.decay, shared.gates.beta, shared.overlaps, at, line);
}

__device__ __forceinline__ void full_size(Full& shared, const Place& at, const Inputs& in, bool present) {
    if (!present) return store_zeros<1>(at, threadIdx.x);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, quad = lane >> 2, slot = lane & 3;
    // The line of this thread. The quad's 4 lines are those whose products its threads get.
    const int line = 32 * warp + (INT8 ? 2 * quad + (slot & 1 ? 16 : 0) + (slot >> 1)
                                       : quad + (slot & 1 ? 8 : 0) + (slot >> 1) * 16);
    const Values<1> values(at, line);
    if (warp == 0) {
        if (lane == 0)
            fetch_rows(&shared.arrived, shared.stored, at.state, FULL_BYTES, shared.buffer, at.tokens, at.filled);
        const Vectors probe = load_vectors(shared, at, lane, in.query_scale);
        store_vectors(shared, at, lane, probe);
        if (lane == 0) shared.gates.unit = probe.unit;
    } else if (warp == 1) {
        share_gates(shared.gates, at, in, lane);
    }
    __syncthreads();
    wait(&shared.arrived);

    const float unit = slot & 1 ? shared.gates.unit : in.query_scale * shared.gates.unit;
    const float times = unit * shared.gates.stored_weight;
    float2 found[PAIRS][2];
#pragma unroll
    for (int pair = 0; pair < PAIRS; pair++) {
        const Parts parts = load_parts(shared.probes, pair, lane);
        if (warp == 3 && at.filled) {
            const float2 product = row_products(parts, lane, shared.stored, shared.buffer);  // only the tokens matter
            if (quad < KEPT)
                store_weight(shared.weights[quad], shared.buffer + quad * ROW, 4 * pair + slot,
                             product.y * unit * shared.gates.token_weights[quad]);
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
    // Each thread has one vector times the quad's 4 lines, and needs its own line times all vectors. Hand them out by
    // way of this warp's part of the state, which is no longer needed.
    float4(*handed)[8][4] = reinterpret_cast<float4(*)[8][4]>(shared.stored + warp * (FULL_BYTES / WARPS));
#pragma unroll
    for (int pair = 0; pair < PAIRS; pair++)
        handed[pair][quad][slot] = {found[pair][0].x * times, found[pair][0].y * times, found[pair][1].x * times,
                                    found[pair][1].y * times};
    if (at.filled)
        __syncthreads();
    else
        __syncwarp();
    Products<1> state;
#pragma unroll
    for (int v = 0; v < VECTORS; v++)
        state.x[v][0] = reinterpret_cast<const float*>(&handed[v / 4][quad][v % 4])[slot];
#pragma unroll 1
    for (int i = 0; i < at.filled; i++) state.add_row(shared.buffer + i * ROW, line, shared.weights[i]);
    take_tokens(state, values, shared.gates.decay, shared.gates.beta, shared.overlaps, at, line);
}

// As `decode` in `decode.cu`, but `mixed`, `a`, `b` and `out` have `TOKENS` rows per request, and `filled` one entry
// per slot. A request whose buffer has no room is left alone, gets zeros, and is counted in `overflows`.
extern "C" __global__ void check(const uint16_t* __restrict__ mixed, const uint16_t* __restrict__ a,
                                 const uint16_t* __restrict__ b, const float* __restrict__ A_log,
                                 const Bias* __restrict__ dt_bias, uint16_t* __restrict__ out, char* __restrict__ pool,
                                 float* __restrict__ totals, const int* __restrict__ slots,
                                 const int* __restrict__ filled, float query_scale, int requests, const Layer layer,
                                 int* __restrict__ overflows) {
    __shared__ union {
        Full full;
        Middle middle[WARPS / 2];
        Low low[WARPS];
    } shared;
    const Inputs in = {mixed, a, b, A_log, dt_bias, slots, filled, requests, query_scale};
    // `threads`: how many of them share the state
    auto present = [&](const Place& at, int threads) {
        const bool room = at.filled + T <= PERIOD;
        if (at.slot >= 0 && !room && threadIdx.x % threads == 0) atomicAdd(overflows, 1);
        return at.slot >= 0 && room;
    };
    share_out(
        in, {pool, totals}, layer, out, [&](const Place& at) { full_size(shared.full, at, in, present(at, 128)); },
        [&](int i, const Place& at, bool idle) {
            rank_16(shared.middle[i], at, in, idle, !idle && present(at, 64));
        },
        [&](int i, const Place& at, bool idle) {
            low_rank(shared.low[i], at, in, idle, !idle && present(at, 32));
        });
}
