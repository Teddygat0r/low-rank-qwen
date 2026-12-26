// The small steps around a check of guessed tokens (`check.cu`, `guessing.py`). Each replaces several PyTorch operations.
// Compiled with -DHEADS -DPERIOD.
#include <cstdint>

// Before a write-back: marks the rows from `filled` on as empty, in all layers, for the kernels that only look at
// `totals`. From then on the buffers count as empty. One group of 32 threads per request.
extern "C" __global__ void close(float* __restrict__ totals, const int* __restrict__ slots, int* __restrict__ filled,
                                 int layers, int all_slots) {
    const int slot = slots[blockIdx.x];
    if (slot < 0) return;
    const int count = filled[slot];
    __syncthreads();
    for (int i = threadIdx.x; i < layers * HEADS; i += 32) {
        float* own = totals + ((int64_t(i / HEADS) * all_slots + slot) * HEADS + i % HEADS) * PERIOD;
        for (int row = count; row < PERIOD; row++) own[row] = __builtin_huge_valf();
    }
    if (threadIdx.x == 0) filled[slot] = 0;
}

// After a check: tokens 0 to `last` of it count. `answers` counts the launches.
extern "C" __global__ void accept(const int* __restrict__ slots, const int64_t* __restrict__ last,
                                  int* __restrict__ filled, int* __restrict__ answers, int requests) {
    const int i = blockIdx.x * 32 + threadIdx.x;
    if (i < requests && slots[i] >= 0) filled[slots[i]] += int(last[i]) + 1;
    if (i == 0) ++*answers;
}
