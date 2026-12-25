// Matrix products and small helpers for one warp (32 threads), used by the kernels here.
//
// A thread is at place `l = thread % 4` of group `g = thread / 4`. The products are those of the tensor cores
// (`mma.sync`, PTX ISA, "Matrix Fragments for mma"): `C[16, 8] += A[16, k] B[k, 8]`, where a thread holds rows `g`
// and `g + 8` of A, column `g` of B, and `C[g, 2 l], C[g, 2 l + 1], C[g + 8, 2 l], C[g + 8, 2 l + 1]`.
#pragma once
#include <cstdint>

using u16 = uint16_t;
using u32 = uint32_t;
#define FN __device__ __forceinline__
#define UNROLL _Pragma("unroll")  // every loop here has a small fixed length, and arrays must end up in registers

constexpr u32 ALL = 0xffffffff;

FN u32 bits(float x) { return __float_as_uint(x); }
FN float real(u32 x) { return __uint_as_float(x); }

FN float reciprocal(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

FN float reciprocal_root(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Bytes of `{high, low}` picked by the four hexadecimal digits of `pick`, 0 to 3 from `low`.
FN u32 bytes(u32 low, u32 high, u32 pick) { return __byte_perm(low, high, pick); }

// k = 16 numbers in bfloat16, two per register: A holds k = 2 l, 2 l + 1 in a0, a1 and 8 more in a2, a3.
FN void mma_bf16(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// k = 8 numbers of which only the leading 11 bits count (TF32): k = l in a0, a1, b0 and l + 4 in a2, a3, b1.
FN void mma_tf32(float (&c)[4], float a0, float a1, float a2, float a3, float b0, float b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(bits(a0)), "r"(bits(a1)), "r"(bits(a2)), "r"(bits(a3)), "r"(bits(b0)), "r"(bits(b1)));
}

// k = 32 numbers in int8, four per register: k = 4 l + (0..3) in a0, a1, b0 and 16 more in a2, a3, b1.
FN void mma_s8(int (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

FN void mma_s8u8(int (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// The part of `x` that TF32 holds exactly. `x - leading(x)` holds the next 11 bits.
FN float leading(float x) { return real(bits(x) & 0xffffe000); }

// An integer below 2^22 in size is the float `x - INTEGER` when its bits are added to those of INTEGER, and back.
constexpr float INTEGER = 12582912.f;  // 1.5 * 2^23
constexpr u32 INTEGER_BITS = 0x4b400000;

// Random numbers of one thread.
struct Random {
    u32 state;
    FN u32 next() {
        state += 0x9e3779b9;
        u32 x = state * 0xd1b54a35;
        return (x ^ (x >> 15)) * 0x2c1b3c6d;
    }
};

// Two floats as bfloat16 numbers in one register, each rounded up or down at random but right on average.
FN u32 round_pair(float low, float high, u32 random) {
    return bytes(bits(low) + (random & 0xffff), bits(high) + (random >> 16), 0x7632);
}

// In int8. `x + noise` rounded down is a random rounding of x: with FLOOR added and the noise in units of 1 / 256, that
// integer is byte 1 of the float. For sizes up to 127.
constexpr u32 FLOOR_BITS = 0x47400000;  // 49152 = 1.5 * 2^15

FN u32 round_four(const float* x, float factor, u32 random) {
    const u32 a = bits(fmaf(x[0], factor, real(FLOOR_BITS | (random & 0xff))));
    const u32 b = bits(fmaf(x[1], factor, real(FLOOR_BITS | ((random >> 8) & 0xff))));
    const u32 c = bits(fmaf(x[2], factor, real(FLOOR_BITS | ((random >> 16) & 0xff))));
    const u32 d = bits(fmaf(x[3], factor, real(FLOOR_BITS | (random >> 24))));
    return bytes(bytes(a, b, 0x0051), bytes(c, d, 0x0051), 0x5410);
}

// The scale for numbers of which `largest` is the largest, in bfloat16. `delayed._store_int8` has 126.5 here; what
// rounding adds, 1 / 256 for the scale and a little for numbers in f16, must not lead beyond 127.
FN float scale_for(float largest) { return real((bits(fmaxf(largest * (1 / 126.25f), 1e-30f)) + 0x8000) & 0xffff0000); }

FN float larger(float a, float b, float c, float d) {
    return fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
}
