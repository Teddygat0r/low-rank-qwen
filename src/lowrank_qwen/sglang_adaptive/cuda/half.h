// Arithmetic in half precision (f16), two numbers per register and instruction, for states in int8.
//
// An 8-bit number `u` is the f16 number `u 2^-24` as it is: these smallest numbers are linear in their bits. So one
// `fma` turns two bytes into two scaled numbers, exactly rounded, and one `add` at the end leaves integers in bytes.
// f16 has 11 bits, so what rounding adds here is a sixteenth or less of a step of int8.
#pragma once
#include "warp.h"

// int8 `x` is the byte `x ^ 0x80` minus 128.
constexpr float BYTE = 16777216.f;                     // 2^24: one step of `BYTES` in f16 is 1 / BYTE
constexpr float LARGEST_FACTOR = 32768.f;              // so the largest number made from bytes is 1 / 4

FN u32 fma_f16(u32 a, u32 b, u32 c) {
    u32 d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

FN u32 mul_f16(u32 a, u32 b) {
    u32 d;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

FN u32 add_f16(u32 a, u32 b) {
    u32 d;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

FN u32 abs_f16(u32 a) {
    u32 d;
    asm("abs.f16x2 %0, %1;" : "=r"(d) : "r"(a));
    return d;
}

FN u32 larger_f16(u32 a, u32 b) {
    u32 d;
    asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(abs_f16(a)), "r"(abs_f16(b)));
    return d;
}

FN u32 to_f16(float low, float high) {
    u32 d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(high), "f"(low));
    return d;
}

FN float low_f16(u32 x) {
    float y;
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"((u16)x));
    return y;
}
FN float high_f16(u32 x) { return low_f16(x >> 16); }

// k = 16 numbers in f16, held like those of `mma_bf16`. C is in f16 as well: columns 2 l and 2 l + 1 in one register,
// of row g in c0 and of row g + 8 in c1.
FN void mma_f16(u32& c0, u32& c1, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// The same for k = 8, with k = 2 l, 2 l + 1 in a0, a1 and b.
FN void mma_f16(u32& c0, u32& c1, u32 a0, u32 a1, u32 b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a0), "r"(a1), "r"(b));
}

FN void mma_f16(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Turns bytes into numbers: `factor` times what is in bytes 0 and 2 of `x`, where bytes 1 and 3 are 0.
struct Scale {
    u32 factor, offset;
    Scale() = default;
    FN explicit Scale(u32 factors) : factor(factors), offset(mul_f16(factors, 0x80808080)) {}  // - 128 steps
    FN Scale(float low, float high) : Scale(to_f16(low * BYTE, high * BYTE)) {}
    FN u32 operator()(u32 x) const { return fma_f16(x, factor, offset); }
};

// Bytes 0 and 2, and bytes 1 and 3, of numbers in int8. One logical instruction takes one constant and the other from a
// register, which the compiler has to be told.
struct Unpack {
    u32 signs;
    FN Unpack() { asm volatile("mov.b32 %0, 0x80808080;" : "=r"(signs)); }
    FN u32 even(u32 x) const {
        u32 y;
        asm("lop3.b32 %0, %1, %2, 0x00ff00ff, 0x28;" : "=r"(y) : "r"(x), "r"(signs));  // (x ^ signs) & BYTES
        return y;
    }
    FN u32 odd(u32 x) const { return even(x >> 8); }
};

// Rounding at random: adds noise between -1/2 and 1/2 of a step and rounds to the nearest. The noise is a sign and 9
// bits. A register takes it from a pair `a ^ b` of random numbers that no other has; pairs that share one of the two
// are still independent.
constexpr float STEP = 1 / 16384.f;           // a step of int8 is 2^-14 here
constexpr u32 NOISE = 0x81ff81ff;             // units of 2^-24, a sign and up to 511 / 1024 of a step
constexpr u32 STEPS = 0x2e002e00;             // 1.5 / 16: from here to 1 / 8 the numbers in f16 are 2^-14 apart
FN u32 round_f16(u32 x, u32 factor, u32 a, u32 b) {  // the integers are in bytes 0 and 2
    return add_f16(fma_f16(x, factor, (a ^ b) & NOISE), STEPS);
}

// A fast random number after another. Good enough for noise when two of these with different factors are combined.
FN u32 step(u32& state, u32 factor) { return state = state * factor + 0x9e3779b9; }
constexpr u32 FACTOR_A = 0xd1b54a35, FACTOR_B = 0x2c1b3c6d;

// Two floats in f16, each rounded up or down at random but right on average. For factors of many numbers: with the
// nearest, the errors of 1 / scale do not cancel over the 128 scales of bfloat16, and a decay very close to 1 is lost.
FN u32 round_factors(float low, float high, u32 random) {
    return to_f16(real((bits(low) + (random & 0x1fff)) & 0xffffe000), real((bits(high) + (random >> 19)) & 0xffffe000));
}

// 2^n with n rounded down, or its inverse.
FN float power_below(float x) { return real(bits(x) & 0x7f800000); }
FN float inverse_power_above(float x) { return real(0x7e800000 - (bits(x) & 0x7f800000)); }  // 1 / (2 power_below(x))
