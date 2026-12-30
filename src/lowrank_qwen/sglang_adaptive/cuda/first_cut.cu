// The cut of full states after a prompt in plain CUDA: `DelayedStore.compress` (rule `weakest`), for bfloat16 and int8.
// The layout of the pool is described in `delayed.py`.
//
// `cut_state` takes the steps of `adaptive.factor`, one state per block of four warps: start from random mixtures of
// the state's rows, multiply with the state twice and make the directions orthonormal again. It reads the state only
// once, into shared memory. There it is in f16, each line with a scale of its own: 11 bits, more than the rows can
// store. The shared memory of a core has room for four or five states then, which keeps it busy.
//
// With -DKDA=1 and -DRANK=0 for full-size KDA states in int8, whose format `full_layout.h` describes.
#include "subspace.h"
#if KDA
#include "full.h"
#endif

// Mirror the factors so that the first pair is the strongest direction or close to it. Their product stays the same.
// `x` has `left` too, and `spare` is overwritten.
template <int R>
FN void strongest_first(const Vectors<R>& x, Vectors<R>& spare, float (&left)[R], float (&right)[R]) {
    const int me = threadIdx.x & 15;
    float m[R], u = me == 0 ? 1.f : 0.f, w[R];
    overlaps<R>(x, *(Overlaps*)spare, m);
    UNROLL for (int step = 0; step < 6; step++) {  // of the power iteration
        float y = 0;
        UNROLL for (int s = 0; s < R; s++) y += m[s] * __shfl_sync(ALL, u, s);
        if (me >= R) y = 0;
        u = y * reciprocal(fmaxf(real(__reduce_max_sync(ALL, bits(fabsf(y)))), 1e-30f));
    }
    float square = 0;
    UNROLL for (int s = 0; s < R; s++) w[s] = __shfl_sync(ALL, u, s), square += w[s] * w[s];
    w[0] += copysignf(sqrtf(square), w[0]);
    square = 0;
    UNROLL for (int s = 0; s < R; s++) square += w[s] * w[s];
    float to_left = 0, to_right = 0;
    UNROLL for (int s = 0; s < R; s++) to_left += left[s] * w[s], to_right += right[s] * w[s];
    const float factor = 2 * reciprocal(fmaxf(square, 1e-30f));
    UNROLL for (int s = 0; s < R; s++) left[s] -= factor * to_left * w[s], right[s] -= factor * to_right * w[s];
}

// Numbers that share a scale, in int8. `largest` is the largest of them.
struct Rounding {
    float scale, inverse;
    FN explicit Rounding(float largest) {
        // 126.5 and not 127, as the scale itself is rounded.
        scale = real((bits(fmaxf(largest * (1 / 126.5f), 1e-30f)) + 0x8000) & 0xffff0000), inverse = 1 / scale;
    }
    // Up or down at random but right on average, with 16 random bits.
    FN int operator()(float x, u32 random) const { return (int)floorf(x * inverse + (float)random * (1 / 65536.f)); }
};

struct States {
    char* rows;
    const float4* dense;
    const int* slots;
    const int64_t *states, *first_rows, *strongest_rows;
    int slot_rows, heads, pool_slots, first_layer;
    u32 seed;
    // The full state of this block, and a row of the pool.
    FN const float4* full() const {
        const int64_t state = states[blockIdx.y];
        const int layer = (int)(state / ((int64_t)pool_slots * heads)) - first_layer, head = (int)(state % heads);
        return dense + (((int64_t)layer * gridDim.x + blockIdx.x) * heads + head) * DIM * CHUNKS;
    }
    FN char* row(const int64_t* table) const {
        return rows + (table[blockIdx.y] + (int64_t)slots[blockIdx.x] * slot_rows) * (INT8 ? INT8_ROW : ROW);
    }
    FN Random random() const {
        return {seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + threadIdx.x) * 0x27d4eb2f};
    }
};

// Load the state of this block, and random mixtures of its lines to start from.
template <int R>
FN void load_state(Space<R>& sm, const States& in, const float* probe) {
    const int t = threadIdx.x, warp = t >> 5;
    const float4* full = in.full();
    float most = 0;
    UNROLL for (int i = 0; i < 32; i += 8) {
        float4 x[8];
        UNROLL for (int k = 0; k < 8; k++) x[k] = full[t + 128 * (i + k)];
        UNROLL for (int k = 0; k < 8; k++) {
            const int line = 4 * (i + k) + warp;
            const float largest =
                fmaxf(real(__reduce_max_sync(ALL, bits(larger(x[k].x, x[k].y, x[k].z, x[k].w)))), 1e-30f);
            most = fmaxf(most, largest);
            const float to_line = inverse_power_above(largest);
            sm.state[line][chunk_at(line, t & 31)] = halves(x[k], to_line);
            if ((t & 31) == 0) sm.scale[line] = 1 / to_line;
        }
    }
    UNROLL for (int n = 0; n < R; n++) number(sm.left, n, t) = probe[t * R + n];
    if ((t & 31) == 0) sm.largest[warp] = most;
    __syncthreads();
}

template <int R>
FN void cut_state(const States& in, const float* probe) {
    __shared__ Space<R> sm;
    const int t = threadIdx.x, warp = t >> 5;
    load_state(sm, in, probe);
    const float unit = larger(sm.largest[0], sm.largest[1], sm.largest[2], sm.largest[3]), to_unit = 1 / unit;

    multiply_transposed<R>(sm, sm.left, sm.right, to_unit);
    __syncthreads();
    orthonormalize<R>(sm.right, sm.left);
    UNROLL for (int round = 0; round < 2; round++) {
        multiply<R>(sm, sm.right, sm.left, to_unit);
        __syncthreads();
        multiply_transposed<R>(sm, sm.left, sm.right, to_unit);
        __syncthreads();
        orthonormalize<R>(sm.right, sm.left);
    }
    multiply<R>(sm, sm.right, sm.left, to_unit);
    __syncthreads();

    float left[R], right[R];
    UNROLL for (int n = 0; n < R; n++) left[n] = number(sm.left, n, t), right[n] = number(sm.right, n, t);
    __syncthreads();
    if (INT8) {
        strongest_first<R>(sm.left, sm.right, left, right);
        __syncthreads();
    }

    // The rows, in place of the state. In int8 row 0 is `left` of the strongest direction in bfloat16, row R `right`.
    constexpr int BYTES = INT8 ? INT8_ROW : ROW;
    char(&rows)[17][BYTES] = *(char(*)[17][BYTES])sm.state;
    Random random = in.random();
    UNROLL for (int n = 0; n < R; n++) {
        const float a = left[n] * unit, b = right[n];
        const u32 noise = random.next();
        if (!INT8 || n == 0) {
            const u32 both = round_pair(a, b, noise);
            *(u16*)&rows[n][2 * t] = both, *(u16*)(INT8 ? &rows[R][2 * t] : &rows[n][2 * DIM + 2 * t]) = both >> 16;
            continue;
        }
        const Rounding to_left(real(__reduce_max_sync(ALL, bits(fabsf(a)))));
        const Rounding to_right(real(__reduce_max_sync(ALL, bits(fabsf(b)))));
        rows[n][t] = to_left(a, noise & 0xffff), rows[n][DIM + t] = to_right(b, noise >> 16);
        if ((t & 31) == 0) {
            *(u16*)&rows[n][2 * DIM + 2 * warp] = bits(to_left.scale) >> 16;
            *(u16*)&rows[n][2 * DIM + 8 + 2 * warp] = bits(to_right.scale) >> 16;
        }
    }
    __syncthreads();
    char *first = in.row(in.first_rows), *strongest = INT8 ? in.row(in.strongest_rows) : nullptr;
    for (int i = t; i < (R + INT8) * BYTES / 16; i += 128) {
        const int n = i / (BYTES / 16), at = i % (BYTES / 16) * 16;
        if (INT8 && at == 2 * DIM && (n == 0 || n == R)) continue;  // no scales there
        *(uint4*)((n < R ? first + n * BYTES : strongest) + at) = *(const uint4*)&rows[n][at];
    }
}

// A state that is stored in full, two lines in a row of the pool.
FN void round_state(const States& in) {
    const int t = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float4* full = in.full();
    char* first = in.row(in.first_rows);
    Random random = in.random();
    UNROLL for (int part = 0; part < 4; part++) {
        float4 x[8];
        UNROLL for (int i = 0; i < 8; i++) x[i] = full[(32 * warp + 8 * part + i) * CHUNKS + t];
        UNROLL for (int i = 0; i < 8; i++) {
            const int line = 32 * warp + 8 * part + i;
            char* row = first + (line >> 1) * (INT8 ? INT8_ROW : ROW);
            const u32 noise[2] = {random.next(), random.next()};
            if (INT8) {
                const u32 most = __reduce_max_sync(0xffu << (t & 24), bits(larger(x[i].x, x[i].y, x[i].z, x[i].w)));
                const Rounding to(real(most));
                const u32 low = bytes(to(x[i].x, noise[0] & 0xffff), to(x[i].y, noise[0] >> 16), 0x0040);
                const u32 high = bytes(to(x[i].z, noise[1] & 0xffff), to(x[i].w, noise[1] >> 16), 0x0040);
                *(u32*)(row + (line & 1) * DIM + 4 * t) = bytes(low, high, 0x5410);
                if ((t & 7) == 0) *(u16*)(row + 2 * DIM + (line & 1) * 8 + (t >> 2)) = bits(to.scale) >> 16;
            } else {
                *(uint2*)(row + (line & 1) * 2 * DIM + 8 * t) = {round_pair(x[i].x, x[i].y, noise[0]),
                                                                 round_pair(x[i].z, x[i].w, noise[1])};
            }
        }
    }
}

extern "C" __global__ void first_cut(char* rows, const float4* dense, const int* slots, const int64_t* states,
                                     const int64_t* first_rows, const int64_t* strongest_rows, int slot_rows, int heads,
                                     int pool_slots, int first_layer, u32 seed, const float* probe) {
    const States in = {rows,      dense, slots,      states,      first_rows, strongest_rows,
                       slot_rows, heads, pool_slots, first_layer, seed};
#if RANK == 0 && KDA && INT8
    __shared__ Space<DIRECTIONS> sm;
    load_state(sm, in, probe);
    // The same bits for the whole block.
    Random random = {seed ^ (blockIdx.y * 0x85ebca6b + blockIdx.x * 0xc2b2ae35 + 128) * 0x27d4eb2f};
    store_full(sm, {in.row(first_rows), in.row(strongest_rows)}, 3, random.next());
#elif RANK == 0
    round_state(in);
#else
    cut_state<RANK>(in, probe);
#endif
}
