// How a KDA state of full size is stored in int8 (`sglang_kda.store`), for the kernels that read and write it.
//
// `state = left right^T + rest`: 4 strong directions in bfloat16, and what they leave in int8 with a scale per line and
// one per key channel. Both ideas are LeapQuant's (arXiv 2609.38166, Apache-2.0), also `by_key = sqrt(mean |rest|)`;
// the code is ours. What differs is the rounding: number n of channel c stands for `(n - shift) by_line by_key`, where
// the shift is between -1/2 and 1/2, another one for every channel and at every write-back. So rounding to the nearest
// is right on average, and a channel that fades slowly does fade. Rounding at random is so too, but with twice the
// squared error.
//
// The bytes are in two pieces, as the first is what `uneven.places` has for a full-size state: 64 rows, then 6 more.
// The numbers of a line are in 8 parts of 16, part i at place `i ^ (line & 7)`: threads that load the same part of 8
// lines find them in different banks of the shared memory.
#pragma once
#include <cstdint>

constexpr int DIRECTIONS = 4;
constexpr int BY_LINE = 128 * 128;                   // where the scales of the lines start, 128 in bfloat16
constexpr int RIGHTS = BY_LINE + 256;                // the directions, 4 x 128 in bfloat16
constexpr int LEFTS = RIGHTS + DIRECTIONS * 256;     // the same for the lines
constexpr int BY_KEY = LEFTS + DIRECTIONS * 256;     // the scales of the channels, 128 in bfloat16
constexpr int SHIFT = BY_KEY + 256;                  // from which 32 bits all shifts are made
constexpr int FIRST_PIECE = 64 * 272;                // bytes

// The shift of channel `c`: the golden ratio spreads those of neighbours evenly.
__device__ __forceinline__ float shift_of(uint32_t start, int c) {
    return float(int32_t(start + uint32_t(c) * 0x9e3779b9u)) * (1 / 4294967296.f);
}

// The byte of the numbers where part `part` of a line starts.
__device__ __forceinline__ int part_at(int line, int part) { return line * 128 + (part ^ (line & 7)) * 16; }
