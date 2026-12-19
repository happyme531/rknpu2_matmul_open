#ifndef RK_NPU_I8_REFERENCE_H
#define RK_NPU_I8_REFERENCE_H

#include <algorithm>
#include <cstdint>
#include <cstring>
#if defined(__aarch64__) && defined(__linux__)
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace rknpu2_matmul_open::tune {

#if defined(__aarch64__) && defined(__linux__)
// Compute 16 output columns independently of all device packing and tiling.
// Interleave four consecutive K rows of the original B for SDOT. A small
// panel stays in L1 while we reuse it for every input row, even on lm_head.
#if defined(__clang__)
__attribute__((target("dotprod")))
#else
__attribute__((target("arch=armv8.2-a+dotprod")))
#endif
inline void reference_16(int M, int N, int K, const int8_t* a, const int8_t* b, int32_t* out) {
    constexpr int chunk = 256;
    alignas(64) int8_t panel[chunk * 16];
    for (int first = 0; first < K; first += chunk) {
        const int len = std::min(chunk, K - first);
        for (int k = 0; k < len; k += 4) {
            const int8_t* p = b + size_t(first + k) * N;
            const int8x16x4_t rows = {vld1q_s8(p), vld1q_s8(p + N),
                                      vld1q_s8(p + 2*N), vld1q_s8(p + 3*N)};
            vst4q_s8(panel + k * 16, rows);
        }
        for (int m = 0; m < M; ++m) {
            const auto* row = a + size_t(m) * K + first;
            auto* dst = out + size_t(m) * N;
            int32x4_t sums[4];
            for (int i = 0; i < 4; ++i)
                sums[i] = first ? vld1q_s32(dst + 4*i) : vdupq_n_s32(0);
            for (int k = 0; k < len; k += 4) {
                int32_t word;
                std::memcpy(&word, row + k, sizeof(word));
                const auto x = vreinterpretq_s8_s32(vdupq_n_s32(word));
                const auto* p = panel + k * 16;
#pragma GCC unroll 4
                for (int i = 0; i < 4; ++i)
                    sums[i] = vdotq_s32(sums[i], vld1q_s8(p + 16*i), x);
            }
            for (int i = 0; i < 4; ++i)
                vst1q_s32(dst + 4*i, sums[i]);
        }
    }
}
#endif

// Full row-major product, including N tails. INT32 conversion at the end
// has the same modulo-2^32 semantics as summing the INT8 wave partials.
inline void i8_reference(int M, int N, int K, const int8_t* a, const int8_t* b,
                         int32_t* out, int threads) {
#if defined(__aarch64__) && defined(__linux__)
    const bool dot = K % 4 == 0 && (getauxval(AT_HWCAP) & HWCAP_ASIMDDP);
#endif
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int n = 0; n < N; n += 16) {
#if defined(__aarch64__) && defined(__linux__)
        if (dot && N - n >= 16) {
            reference_16(M, N, K, a, b + n, out + n);
            continue;
        }
#endif
        const int width = std::min(16, N - n);
        for (int m = 0; m < M; ++m) {
            int64_t sums[16]{};
            for (int k = 0; k < K; ++k) {
                const int x = a[size_t(m) * K + k];
                for (int j = 0; j < width; ++j)
                    sums[j] += x * b[size_t(k) * N + n + j];
            }
            for (int j = 0; j < width; ++j)
                out[size_t(m) * N + n + j] = int32_t(sums[j]);
        }
    }
}

} // namespace rknpu2_matmul_open::tune
#endif
