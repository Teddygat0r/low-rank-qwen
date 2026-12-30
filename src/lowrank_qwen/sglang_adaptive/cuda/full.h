// Store a full state in the format of `full_layout.h`. The block has it in shared memory (`subspace.h`).
#pragma once
#include "full_layout.h"
#include "subspace.h"

// Where a state is in the pool.
struct Pieces {
    char *first, *second;
    FN char* at(int byte) const { return byte < FIRST_PIECE ? first + byte : second + (byte - FIRST_PIECE); }
};

FN float nearest_bf16(float x) {
    u32 pair;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(pair) : "f"(x));
    return real(pair << 16);
}

// `sm.left` has what the directions are found from: any mixtures of the lines, better ones need fewer `rounds`.
FN void store_full(Space<DIRECTIONS>& sm, const Pieces& to, int rounds, u32 random) {
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const float unit = larger(sm.largest[0], sm.largest[1], sm.largest[2], sm.largest[3]), to_unit = 1 / unit;
    for (int round = 0; round < rounds; round++) {
        multiply_transposed<DIRECTIONS>(sm, sm.left, sm.right, to_unit);
        __syncthreads();
        orthonormalize<DIRECTIONS>(sm.right, sm.left);
        multiply<DIRECTIONS>(sm, sm.right, sm.left, to_unit);
        __syncthreads();
    }

    // The directions as they are stored. Rounded to the nearest: the rest makes up for it.
    struct Directions {
        float4 left[DIM], right[DIM], sums[WARPS][CHUNKS];
        float by_line[DIM];
    };
    static_assert(sizeof(Directions) <= sizeof(sm.left) + sizeof(sm.right));
    float left[DIRECTIONS], right[DIRECTIONS];
    UNROLL for (int n = 0; n < DIRECTIONS; n++) {
        left[n] = nearest_bf16(number(sm.left, n, t) * unit), right[n] = nearest_bf16(number(sm.right, n, t));
        *(u16*)to.at(LEFTS + 2 * DIM * n + 2 * t) = bits(left[n]) >> 16;
        *(u16*)to.at(RIGHTS + 2 * DIM * n + 2 * t) = bits(right[n]) >> 16;
    }
    __syncthreads();
    Directions& found = *(Directions*)&sm.left;
    found.left[t] = {left[0], left[1], left[2], left[3]}, found.right[t] = {right[0], right[1], right[2], right[3]};
    __syncthreads();

    // Every warp goes through a quarter of the lines, and a thread has 4 channels.
    float4 r[4];
    UNROLL for (int k = 0; k < 4; k++) r[k] = found.right[4 * lane + k];
    auto rest_of = [&](float (&rest)[4], int line) {
        const uint2 halves = sm.state[line][chunk_at(line, lane)];
        const float scale = -sm.scale[line];
        const float4 l = found.left[line];
        const float x[4] = {low_f16(halves.x), high_f16(halves.x), low_f16(halves.y), high_f16(halves.y)};
        UNROLL for (int k = 0; k < 4; k++)  // with the other sign, which costs nothing
            rest[k] = fmaf(l.w, r[k].w, fmaf(l.z, r[k].z, fmaf(l.y, r[k].y, fmaf(l.x, r[k].x, x[k] * scale))));
    };
    float sums[4] = {0, 0, 0, 0};
    UNROLL for (int i = 0; i < 32; i++) {
        float rest[4];
        rest_of(rest, 4 * i + warp);
        UNROLL for (int k = 0; k < 4; k++) sums[k] += fabsf(rest[k]);
    }
    found.sums[warp][lane] = {sums[0], sums[1], sums[2], sums[3]};
    __syncthreads();
    float to_steps[4], shift[4];
    u32 by_key[4];
    {
        const float4 a = found.sums[0][lane], b = found.sums[1][lane], c = found.sums[2][lane], d = found.sums[3][lane];
        const float sum[4] = {a.x + b.x + c.x + d.x, a.y + b.y + c.y + d.y,  //
                              a.z + b.z + c.z + d.z, a.w + b.w + c.w + d.w};
        UNROLL for (int k = 0; k < 4; k++) {
            const float mean = fmaxf(sum[k] * (1.f / DIM), 1e-30f), scale = nearest_bf16(mean * reciprocal_root(mean));
            by_key[k] = bits(scale), to_steps[k] = -reciprocal(scale), shift[k] = shift_of(random, 4 * lane + k);
        }
    }
    if (warp == 0)
        *(uint2*)to.at(BY_KEY + 8 * lane) = {bytes(by_key[0], by_key[1], 0x7632), bytes(by_key[2], by_key[3], 0x7632)};
    if (t == 0) *(u32*)to.at(SHIFT) = random;

    UNROLL for (int i = 0; i < 32; i++) {
        const int line = 4 * i + warp;
        float x[4];
        rest_of(x, line);
        UNROLL for (int k = 0; k < 4; k++) x[k] *= to_steps[k];
        const float most = real(__reduce_max_sync(ALL, bits(larger(x[0], x[1], x[2], x[3]))));
        // At most 126 steps, a little more as both scales are rounded, and the shift.
        const float by_line = nearest_bf16(fmaxf(most * (1 / 126.f), 1e-30f)), per_step = reciprocal(by_line);
        u32 n[4];
        UNROLL for (int k = 0; k < 4; k++)
            n[k] = bits(fmaf(x[k], per_step, shift[k]) + 12582912.f);  // the number is in the last byte
        *(u32*)(to.first + part_at(line, lane >> 2) + 4 * (lane & 3)) =
            bytes(bytes(n[0], n[1], 0x0040), bytes(n[2], n[3], 0x0040), 0x5410);
        if (lane == 0) found.by_line[line] = by_line;
    }
    __syncthreads();
    *(u16*)to.at(BY_LINE + 2 * t) = bits(found.by_line[t]) >> 16;
}
