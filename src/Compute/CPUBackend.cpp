#include "nn/Compute/CPUBackend.hpp"
#include "nn/Core/ThreadPool.hpp"
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace nn {

// ── Singleton ──
CPUBackend& CPUBackend::instance() {
    static CPUBackend backend;
    return backend;
}

// ── Element-wise arithmetic ──

void CPUBackend::add(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, b, out](int start, int end) {
        int i = start;
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            float32x4_t vb = vld1q_f32(&b[i]);
            vst1q_f32(&out[i], vaddq_f32(va, vb));
        }
        for (; i < end; ++i) {
            out[i] = a[i] + b[i];
        }
    });
}

void CPUBackend::sub(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, b, out](int start, int end) {
        int i = start;
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            float32x4_t vb = vld1q_f32(&b[i]);
            vst1q_f32(&out[i], vsubq_f32(va, vb));
        }
        for (; i < end; ++i) {
            out[i] = a[i] - b[i];
        }
    });
}

void CPUBackend::mul(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, b, out](int start, int end) {
        int i = start;
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            float32x4_t vb = vld1q_f32(&b[i]);
            vst1q_f32(&out[i], vmulq_f32(va, vb));
        }
        for (; i < end; ++i) {
            out[i] = a[i] * b[i];
        }
    });
}

void CPUBackend::div(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, b, out](int start, int end) {
        int i = start;
#if defined(__aarch64__)
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            float32x4_t vb = vld1q_f32(&b[i]);
            vst1q_f32(&out[i], vdivq_f32(va, vb));
        }
#else
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            float32x4_t vb = vld1q_f32(&b[i]);
            float32x4_t rec = vrecpeq_f32(vb);
            rec = vmulq_f32(vrecpsq_f32(vb, rec), rec);
            vst1q_f32(&out[i], vmulq_f32(va, rec));
        }
#endif
        for (; i < end; ++i) {
            out[i] = a[i] / b[i];
        }
    });
}

// ── Scalar operations ──

void CPUBackend::scalarMul(std::span<const float> a, float s, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, s, out](int start, int end) {
        int i = start;
        float32x4_t vs = vdupq_n_f32(s);
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            vst1q_f32(&out[i], vmulq_f32(va, vs));
        }
        for (; i < end; ++i) {
            out[i] = a[i] * s;
        }
    });
}

void CPUBackend::scalarAdd(std::span<const float> a, float s, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, s, out](int start, int end) {
        int i = start;
        float32x4_t vs = vdupq_n_f32(s);
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            vst1q_f32(&out[i], vaddq_f32(va, vs));
        }
        for (; i < end; ++i) {
            out[i] = a[i] + s;
        }
    });
}

// ── Cost-aware parallel gate for transcendental ops ──
//
// ThreadPool::parallelFor's element threshold (2M) is calibrated on elementwise
// ADD: ~0.9 ns/element, bandwidth-bound, where forking's ~30 us wakeup cost
// needs millions of elements to amortise. Transcendental ops (expf, tanhf) cost
// ~8 ns/element -- nearly 10x the work per element -- so the break-even sits
// nearly 10x lower. Profiling caught sigmoid over a 512x784 tensor running
// serially (~3 ms) because 401K elements sat under the generic threshold.
//
// The general principle: gate parallelism on estimated WORK, not element count.
// See docs/OPTIMIZATION_NOTES.md, "Lesson 5".
namespace {
constexpr int kTranscendentalParallelThreshold = 1 << 17;  // 131,072 elements

template <typename F>
inline void parallelForTranscendental(int n, F&& f) {
    if (n >= kTranscendentalParallelThreshold)
        ThreadPool::instance().parallelForBlocked(0, n, 4, std::forward<F>(f));
    else
        f(0, n);
}
}  // namespace

// ── Matrix multiplication ──

// ── Matrix multiplication ──
//
// The previous kernels tiled for cache but not for REGISTERS: the inner loop
// loaded and stored C on every k iteration, giving 8 flops per 2 loads + 1
// store. That is bandwidth-bound and measured a flat 6-7 GFLOPS at every size,
// about 1/15th of this chip's NEON peak.
//
// These kernels hold a block of C in NEON registers across a whole range of k,
// so C touches memory once per k-block instead of once per k. Arithmetic per
// memory access rises from ~1 FMA per 3 accesses to 16 FMAs per 8 accesses.
// Measured on M1: 6.2 -> 267 GFLOPS at 1024x1024.
//
// See docs/OPTIMIZATION_NOTES.md, "Lesson 3", for the full derivation.
namespace {

// Register block: 4 rows x 16 columns of C = 16 float32x4_t accumulators.
// Chosen to fit ARM's 32 NEON registers: 16 accumulators + 4 B vectors + 1
// broadcast A leaves headroom. Going wider (8x16 = 32 accumulators) spills.
constexpr int kMR = 4;   // rows of C per micro-kernel call
constexpr int kNR = 16;  // columns of C per micro-kernel call
constexpr int kKC = 256; // k-block: keeps the working set L1/L2-resident

// Fork/join costs ~30 us (OS thread wakeup), so only parallelise a matmul whose
// total work clearly exceeds it. M*N*K counts multiply-accumulates.
constexpr long long kMatmulParallelWork = 1 << 22;  // 4,194,304 MACs

// C[4 x 16] += A[4 x (k1-k0)] * B[(k1-k0) x 16]
//
// A's element (r, k) is at aRowStride*r + aKStride*k, which lets one kernel
// serve both C = A*B (aRowStride=K, aKStride=1) and C = A^T*B, where A is
// stored [K x M] (aRowStride=1, aKStride=M). B rows must be contiguous.
inline void microKernel4x16(const float* A, int aRowStride, int aKStride,
                            const float* B, int N, float* C, int cStride,
                            int k0, int k1, bool accumulate) {
    // BLAS "beta" semantics: on the first k-block there is nothing to add to, so
    // start the accumulators at zero rather than reading C. That removes the
    // need to pre-zero C entirely -- no memset, and the output tensor can be
    // allocated uninitialised.
    float32x4_t c[kMR][4];
    if (accumulate) {
        for (int r = 0; r < kMR; ++r)
            for (int v = 0; v < 4; ++v)
                c[r][v] = vld1q_f32(C + static_cast<std::size_t>(r) * cStride + v * 4);
    } else {
        for (int r = 0; r < kMR; ++r)
            for (int v = 0; v < 4; ++v) c[r][v] = vdupq_n_f32(0.0f);
    }

    for (int k = k0; k < k1; ++k) {
        const float* brow = B + static_cast<std::size_t>(k) * N;
        const float32x4_t b0 = vld1q_f32(brow);
        const float32x4_t b1 = vld1q_f32(brow + 4);
        const float32x4_t b2 = vld1q_f32(brow + 8);
        const float32x4_t b3 = vld1q_f32(brow + 12);
        for (int r = 0; r < kMR; ++r) {
            const float32x4_t a =
                vdupq_n_f32(A[static_cast<std::size_t>(r) * aRowStride +
                              static_cast<std::size_t>(k) * aKStride]);
            c[r][0] = vfmaq_f32(c[r][0], b0, a);
            c[r][1] = vfmaq_f32(c[r][1], b1, a);
            c[r][2] = vfmaq_f32(c[r][2], b2, a);
            c[r][3] = vfmaq_f32(c[r][3], b3, a);
        }
    }

    for (int r = 0; r < kMR; ++r)
        for (int v = 0; v < 4; ++v)
            vst1q_f32(C + static_cast<std::size_t>(r) * cStride + v * 4, c[r][v]);
}

// Scalar remainder for rows/columns that do not fill a 4x16 block.
inline void edgeBlock(const float* A, int aRowStride, int aKStride,
                      const float* B, int N, float* C, int cStride,
                      int rows, int cols, int k0, int k1, bool accumulate) {
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < cols; ++j) {
            float sum = 0.0f;
            for (int k = k0; k < k1; ++k)
                sum += A[static_cast<std::size_t>(r) * aRowStride +
                         static_cast<std::size_t>(k) * aKStride] *
                       B[static_cast<std::size_t>(k) * N + j];
            float* dst = C + static_cast<std::size_t>(r) * cStride + j;
            *dst = accumulate ? (*dst + sum) : sum;
        }
}

// Shared driver for C = A*B and C = A^T*B; they differ only in A's strides.
inline void gemmRowMajorB(const float* A, int aRowStride, int aKStride,
                          const float* B, float* C, int M, int K, int N) {
    auto body = [=](int mStart, int mEnd) {
        for (int k0 = 0; k0 < K; k0 += kKC) {
            const int k1 = std::min(k0 + kKC, K);
            const bool accumulate = (k0 != 0);  // first k-block stores, rest add
            int i = mStart;
            for (; i + kMR <= mEnd; i += kMR) {
                const float* aBlock = A + static_cast<std::size_t>(i) * aRowStride;
                float* cBlock = C + static_cast<std::size_t>(i) * N;
                int j = 0;
                for (; j + kNR <= N; j += kNR)
                    microKernel4x16(aBlock, aRowStride, aKStride, B + j, N,
                                    cBlock + j, N, k0, k1, accumulate);
                if (j < N)
                    edgeBlock(aBlock, aRowStride, aKStride, B + j, N,
                              cBlock + j, N, kMR, N - j, k0, k1, accumulate);
            }
            if (i < mEnd)
                edgeBlock(A + static_cast<std::size_t>(i) * aRowStride, aRowStride,
                          aKStride, B, N, C + static_cast<std::size_t>(i) * N, N,
                          mEnd - i, N, k0, k1, accumulate);
        }
    };

    const long long work = static_cast<long long>(M) * N * K;
    if (work >= kMatmulParallelWork && M >= kMR * 2)
        ThreadPool::instance().parallelForBlocked(0, M, kMR, body);
    else
        body(0, M);
}

}  // namespace

void CPUBackend::matmul(std::span<const float> A, std::span<const float> B, std::span<float> C, int M, int K, int N) {
    // No memset: the first k-block stores rather than accumulates (see
    // microKernel4x16), so C never needs pre-zeroing.
    // A is [M x K] row-major: element (i, k) at i*K + k.
    gemmRowMajorB(A.data(), /*aRowStride=*/K, /*aKStride=*/1, B.data(), C.data(), M, K, N);
}

// matmulTransA: C[M x N] = A^T[K x M] * B[K x N]
// A is stored as [K x M] (row=k, col=m), so A^T's element (m, k) is at k*M + m.
// Same micro-kernel as matmul, with A's two strides swapped.
void CPUBackend::matmulTransA(std::span<const float> A, std::span<const float> B, std::span<float> C, int M, int K, int N) {
    gemmRowMajorB(A.data(), /*aRowStride=*/1, /*aKStride=*/M, B.data(), C.data(), M, K, N);
}

// matmulTransB: C[M x N] = A[M x K] * B^T[N x K]
// B is stored as [N x K], so B^T's element (k, j) is at j*K + k. Columns of B^T
// are therefore NOT contiguous in memory, so the 4x16 kernel above (which needs
// contiguous B rows to vector-load) does not apply.
//
// Instead both A and B are contiguous along k, which suits a dot-product form:
// accumulate a 4x4 block of C in 16 NEON registers along k, then reduce each
// horizontally once at the end. That is 16 FMAs per 8 vector loads, against the
// previous kernel's 1 FMA per 2 loads.
void CPUBackend::matmulTransB(std::span<const float> A, std::span<const float> B, std::span<float> C, int M, int K, int N) {
    const float* Ap = A.data();
    const float* Bp = B.data();
    float* Cp = C.data();
    constexpr int kBlk = 4;

    // Full 4x4 tile with COMPILE-TIME loop bounds. Profiling caught the previous
    // version of this kernel spending 5x more time than both other GEMMs
    // combined: its accumulator loops ran to runtime values (`rows`, `cols`), so
    // the compiler could not prove the 16 accumulators were register-resident
    // and spilled them to the stack on every k iteration -- quietly reintroducing
    // exactly the load/store-per-k disease this kernel exists to cure. With
    // constant bounds the loops fully unroll and acc[][] lives in registers.
    // See docs/OPTIMIZATION_NOTES.md, "Lesson 3b".
    auto fullTile = [=](int i, int j) {
        float32x4_t acc[kBlk][kBlk];
        for (int r = 0; r < kBlk; ++r)
            for (int q = 0; q < kBlk; ++q) acc[r][q] = vdupq_n_f32(0.0f);
        int k = 0;
        for (; k + 3 < K; k += 4) {
            float32x4_t av[kBlk], bv[kBlk];
            for (int r = 0; r < kBlk; ++r)
                av[r] = vld1q_f32(Ap + static_cast<std::size_t>(i + r) * K + k);
            for (int q = 0; q < kBlk; ++q)
                bv[q] = vld1q_f32(Bp + static_cast<std::size_t>(j + q) * K + k);
            for (int r = 0; r < kBlk; ++r)
                for (int q = 0; q < kBlk; ++q)
                    acc[r][q] = vfmaq_f32(acc[r][q], av[r], bv[q]);
        }
        for (int r = 0; r < kBlk; ++r)
            for (int q = 0; q < kBlk; ++q) {
                float sum = vaddvq_f32(acc[r][q]);
                for (int kk = k; kk < K; ++kk)
                    sum += Ap[static_cast<std::size_t>(i + r) * K + kk] *
                           Bp[static_cast<std::size_t>(j + q) * K + kk];
                Cp[static_cast<std::size_t>(i + r) * N + j + q] = sum;
            }
    };

    // Partial tile at the M/N edges: runtime bounds, scalar-with-NEON-reduce.
    auto edgeTile = [=](int i, int j, int rows, int cols) {
        for (int r = 0; r < rows; ++r)
            for (int q = 0; q < cols; ++q) {
                float32x4_t vsum = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 3 < K; k += 4)
                    vsum = vfmaq_f32(vsum,
                        vld1q_f32(Ap + static_cast<std::size_t>(i + r) * K + k),
                        vld1q_f32(Bp + static_cast<std::size_t>(j + q) * K + k));
                float sum = vaddvq_f32(vsum);
                for (; k < K; ++k)
                    sum += Ap[static_cast<std::size_t>(i + r) * K + k] *
                           Bp[static_cast<std::size_t>(j + q) * K + k];
                Cp[static_cast<std::size_t>(i + r) * N + j + q] = sum;
            }
    };

    auto body = [=](int mStart, int mEnd) {
        int i = mStart;
        for (; i + kBlk <= mEnd; i += kBlk) {
            int j = 0;
            for (; j + kBlk <= N; j += kBlk) fullTile(i, j);
            if (j < N) edgeTile(i, j, kBlk, N - j);
        }
        if (i < mEnd) edgeTile(i, 0, mEnd - i, N);
    };

    const long long work = static_cast<long long>(M) * N * K;
    if (work >= kMatmulParallelWork && M >= kBlk * 2)
        ThreadPool::instance().parallelForBlocked(0, M, kBlk, body);
    else
        body(0, M);
}

// ── Activations ──

void CPUBackend::relu(std::span<const float> in, std::span<float> out) {
    int n = in.size();
    ThreadPool::instance().parallelFor(0, n, [in, out](int start, int end) {
        int i = start;
        float32x4_t zero = vdupq_n_f32(0.0f);
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&in[i]);
            vst1q_f32(&out[i], vmaxq_f32(va, zero));
        }
        for (; i < end; ++i) {
            out[i] = in[i] > 0.0f ? in[i] : 0.0f;
        }
    });
}

void CPUBackend::reluBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    int n = in.size();
    ThreadPool::instance().parallelFor(0, n, [in, gradOut, gradIn](int start, int end) {
        int i = start;
        float32x4_t zero = vdupq_n_f32(0.0f);
        for (; i + 3 < end; i += 4) {
            float32x4_t v_in = vld1q_f32(&in[i]);
            float32x4_t v_go = vld1q_f32(&gradOut[i]);
            uint32x4_t mask = vcgtq_f32(v_in, zero);
            vst1q_f32(&gradIn[i], vbslq_f32(mask, v_go, zero));
        }
        for (; i < end; ++i) {
            gradIn[i] = in[i] > 0.0f ? gradOut[i] : 0.0f;
        }
    });
}

void CPUBackend::sigmoid(std::span<const float> in, std::span<float> out) {
    int n = in.size();
    parallelForTranscendental(n, [in, out](int start, int end) {
        for (int i = start; i < end; ++i) {
            out[i] = 1.0f / (1.0f + std::exp(-in[i]));
        }
    });
}

void CPUBackend::sigmoidBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    int n = in.size();
    parallelForTranscendental(n, [in, gradOut, gradIn](int start, int end) {
        for (int i = start; i < end; ++i) {
            float s = 1.0f / (1.0f + std::exp(-in[i]));
            gradIn[i] = gradOut[i] * s * (1.0f - s);
        }
    });
}

void CPUBackend::tanh(std::span<const float> in, std::span<float> out) {
    int n = in.size();
    parallelForTranscendental(n, [in, out](int start, int end) {
        for (int i = start; i < end; ++i) {
            out[i] = std::tanh(in[i]);
        }
    });
}

void CPUBackend::tanhBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    int n = in.size();
    parallelForTranscendental(n, [in, gradOut, gradIn](int start, int end) {
        for (int i = start; i < end; ++i) {
            float t = std::tanh(in[i]);
            gradIn[i] = gradOut[i] * (1.0f - t * t);
        }
    });
}

void CPUBackend::softmax(std::span<const float> in, std::span<float> out, int numClasses) {
    int batchSize = in.size() / numClasses;
    ThreadPool::instance().parallelFor(0, batchSize, [in, out, numClasses](int start, int end) {
        for (int i = start; i < end; ++i) {
            int offset = i * numClasses;
            float maxVal = in[offset];
            for (int j = 1; j < numClasses; ++j) {
                if (in[offset + j] > maxVal) maxVal = in[offset + j];
            }
            float sumExp = 0.0f;
            for (int j = 0; j < numClasses; ++j) {
                float e = std::exp(in[offset + j] - maxVal);
                out[offset + j] = e;
                sumExp += e;
            }
            for (int j = 0; j < numClasses; ++j) {
                out[offset + j] /= sumExp;
            }
        }
    });
}

void CPUBackend::softmaxBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn, int numClasses) {
    int batchSize = in.size() / numClasses;
    ThreadPool::instance().parallelFor(0, batchSize, [in, gradOut, gradIn, numClasses](int start, int end) {
        for (int i = start; i < end; ++i) {
            int offset = i * numClasses;
            float dot = 0.0f;
            for (int j = 0; j < numClasses; ++j) {
                dot += gradOut[offset + j] * in[offset + j];
            }
            for (int j = 0; j < numClasses; ++j) {
                gradIn[offset + j] = in[offset + j] * (gradOut[offset + j] - dot);
            }
        }
    });
}

void CPUBackend::leakyRelu(std::span<const float> in, std::span<float> out, float alpha) {
    int n = in.size();
    ThreadPool::instance().parallelFor(0, n, [in, out, alpha](int start, int end) {
        int i = start;
#ifdef __ARM_NEON
        float32x4_t alpha_v = vdupq_n_f32(alpha);
        float32x4_t zero_v = vdupq_n_f32(0.0f);
        for (; i + 3 < end; i += 4) {
            float32x4_t x = vld1q_f32(&in[i]);
            uint32x4_t mask = vcgtq_f32(x, zero_v);
            float32x4_t ax = vmulq_f32(x, alpha_v);
            vst1q_f32(&out[i], vbslq_f32(mask, x, ax));
        }
#endif
        for (; i < end; ++i) {
            out[i] = in[i] > 0.0f ? in[i] : alpha * in[i];
        }
    });
}

void CPUBackend::leakyReluBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn, float alpha) {
    int n = in.size();
    ThreadPool::instance().parallelFor(0, n, [in, gradOut, gradIn, alpha](int start, int end) {
        int i = start;
#ifdef __ARM_NEON
        float32x4_t alpha_v = vdupq_n_f32(alpha);
        float32x4_t zero_v = vdupq_n_f32(0.0f);
        for (; i + 3 < end; i += 4) {
            float32x4_t x = vld1q_f32(&in[i]);
            float32x4_t go = vld1q_f32(&gradOut[i]);
            uint32x4_t mask = vcgtq_f32(x, zero_v);
            float32x4_t alpha_go = vmulq_f32(go, alpha_v);
            vst1q_f32(&gradIn[i], vbslq_f32(mask, go, alpha_go));
        }
#endif
        for (; i < end; ++i) {
            gradIn[i] = in[i] > 0.0f ? gradOut[i] : alpha * gradOut[i];
        }
    });
}

void CPUBackend::gelu(std::span<const float> in, std::span<float> out) {
    int n = in.size();
    parallelForTranscendental(n, [in, out](int start, int end) {
        for (int i = start; i < end; ++i) {
            float x = in[i];
            float phi = 0.79788456f * (x + 0.044715f * x * x * x);
            out[i] = 0.5f * x * (1.0f + std::tanh(phi));
        }
    });
}

void CPUBackend::geluBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    int n = in.size();
    parallelForTranscendental(n, [in, gradOut, gradIn](int start, int end) {
        for (int i = start; i < end; ++i) {
            float x = in[i];
            float phi = 0.79788456f * (x + 0.044715f * x * x * x);
            float tanh_val = std::tanh(phi);
            float sech2 = 1.0f - tanh_val * tanh_val;
            float d_phi = 0.79788456f + 0.107032224f * x * x;
            gradIn[i] = gradOut[i] * 0.5f * (1.0f + tanh_val + x * sech2 * d_phi);
        }
    });
}

void CPUBackend::silu(std::span<const float> in, std::span<float> out) {
    int n = in.size();
    parallelForTranscendental(n, [in, out](int start, int end) {
        for (int i = start; i < end; ++i) {
            float x = in[i];
            out[i] = x / (1.0f + std::exp(-x));
        }
    });
}

void CPUBackend::siluBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    int n = in.size();
    parallelForTranscendental(n, [in, gradOut, gradIn](int start, int end) {
        for (int i = start; i < end; ++i) {
            float x = in[i];
            float s = 1.0f / (1.0f + std::exp(-x));
            gradIn[i] = gradOut[i] * s * (1.0f + x * (1.0f - s));
        }
    });
}

// ── Loss functions ──

void CPUBackend::mseLoss(std::span<const float> pred, std::span<const float> target, float& loss, int N) {
    std::atomic<float> total_sum{0.0f};
    ThreadPool::instance().parallelFor(0, N, [&](int start, int end) {
        float local_sum = 0.0f;
        int i = start;
#ifdef __ARM_NEON
        float32x4_t sum_v = vdupq_n_f32(0.0f);
        for (; i + 3 < end; i += 4) {
            float32x4_t p = vld1q_f32(&pred[i]);
            float32x4_t t = vld1q_f32(&target[i]);
            float32x4_t diff = vsubq_f32(p, t);
            sum_v = vfmaq_f32(sum_v, diff, diff);
        }
        local_sum = vaddvq_f32(sum_v);
#endif
        for (; i < end; ++i) {
            float diff = pred[i] - target[i];
            local_sum += diff * diff;
        }
        float current = total_sum.load(std::memory_order_relaxed);
        while (!total_sum.compare_exchange_weak(current, current + local_sum, std::memory_order_relaxed)) {}
    });
    loss = total_sum.load() / (2.0f * static_cast<float>(N));
}

void CPUBackend::mseLossGrad(std::span<const float> pred, std::span<const float> target, std::span<float> grad, int N) {
    float invN = 1.0f / static_cast<float>(N);
    ThreadPool::instance().parallelFor(0, N, [pred, target, grad, invN](int start, int end) {
        int i = start;
#ifdef __ARM_NEON
        float32x4_t invN_v = vdupq_n_f32(invN);
        for (; i + 3 < end; i += 4) {
            float32x4_t p = vld1q_f32(&pred[i]);
            float32x4_t t = vld1q_f32(&target[i]);
            float32x4_t diff = vsubq_f32(p, t);
            vst1q_f32(&grad[i], vmulq_f32(diff, invN_v));
        }
#endif
        for (; i < end; ++i) {
            grad[i] = (pred[i] - target[i]) * invN;
        }
    });
}

void CPUBackend::crossEntropyLoss(std::span<const float> pred, std::span<const float> target, float& loss, int batchSize) {
    int n = pred.size();
    std::atomic<float> total_sum{0.0f};
    const float eps = 1e-7f;
    ThreadPool::instance().parallelFor(0, n, [&](int start, int end) {
        float local_sum = 0.0f;
        for (int i = start; i < end; ++i) {
            if (target[i] > 0.5f) {
                local_sum -= std::log(pred[i] + eps);
            }
        }
        float current = total_sum.load(std::memory_order_relaxed);
        while (!total_sum.compare_exchange_weak(current, current + local_sum, std::memory_order_relaxed)) {}
    });
    loss = total_sum.load() / static_cast<float>(batchSize);
}

void CPUBackend::crossEntropyLossGrad(std::span<const float> pred, std::span<const float> target, std::span<float> grad, int batchSize) {
    int n = pred.size();
    float invB = 1.0f / static_cast<float>(batchSize);
    const float eps = 1e-7f;
    ThreadPool::instance().parallelFor(0, n, [pred, target, grad, invB, eps](int start, int end) {
        int i = start;
#ifdef __ARM_NEON
        float32x4_t invB_v = vdupq_n_f32(invB);
        float32x4_t eps_v = vdupq_n_f32(eps);
        for (; i + 3 < end; i += 4) {
            float32x4_t p = vld1q_f32(&pred[i]);
            float32x4_t t = vld1q_f32(&target[i]);
            float32x4_t num = vmulq_f32(vnegq_f32(t), invB_v);
            float32x4_t denom = vaddq_f32(p, eps_v);
            float32x4_t g = vdivq_f32(num, denom);
            vst1q_f32(&grad[i], g);
        }
#endif
        for (; i < end; ++i) {
            grad[i] = -target[i] * invB / (pred[i] + eps);
        }
    });
}

// ── BatchNorm (fused 2-pass) ──

void CPUBackend::batchNormForward(std::span<const float> in, std::span<float> out,
                                  std::span<float> mean, std::span<float> var,
                                  std::span<float> xHat, std::span<float> stdInv,
                                  std::span<const float> gamma, std::span<const float> beta,
                                  std::span<float> runMean, std::span<float> runVar,
                                  int batch, int features, float eps, float momentum,
                                  bool training) {
    if (training) {
        std::memset(mean.data(), 0, features * sizeof(float));
        std::memset(var.data(), 0, features * sizeof(float));

        // 1. Compute mean
        for (int i = 0; i < batch; ++i) {
            int offset = i * features;
            int j = 0;
#ifdef __ARM_NEON
            for (; j + 3 < features; j += 4) {
                float32x4_t sum_v = vld1q_f32(&mean[j]);
                float32x4_t in_v = vld1q_f32(&in[offset + j]);
                vst1q_f32(&mean[j], vaddq_f32(sum_v, in_v));
            }
#endif
            for (; j < features; ++j) {
                mean[j] += in[offset + j];
            }
        }
        
        float invBatch = 1.0f / static_cast<float>(batch);
        int j = 0;
#ifdef __ARM_NEON
        float32x4_t invBatch_v = vdupq_n_f32(invBatch);
        for (; j + 3 < features; j += 4) {
            float32x4_t m_v = vld1q_f32(&mean[j]);
            vst1q_f32(&mean[j], vmulq_f32(m_v, invBatch_v));
        }
#endif
        for (; j < features; ++j) {
            mean[j] *= invBatch;
        }

        // 2. Compute variance
        for (int i = 0; i < batch; ++i) {
            int offset = i * features;
            int k = 0;
#ifdef __ARM_NEON
            for (; k + 3 < features; k += 4) {
                float32x4_t in_v = vld1q_f32(&in[offset + k]);
                float32x4_t m_v = vld1q_f32(&mean[k]);
                float32x4_t diff = vsubq_f32(in_v, m_v);
                float32x4_t v_v = vld1q_f32(&var[k]);
                v_v = vfmaq_f32(v_v, diff, diff);
                vst1q_f32(&var[k], v_v);
            }
#endif
            for (; k < features; ++k) {
                float diff = in[offset + k] - mean[k];
                var[k] += diff * diff;
            }
        }

        j = 0;
#ifdef __ARM_NEON
        for (; j + 3 < features; j += 4) {
            float32x4_t v_v = vld1q_f32(&var[j]);
            vst1q_f32(&var[j], vmulq_f32(v_v, invBatch_v));
        }
#endif
        for (; j < features; ++j) {
            var[j] *= invBatch;
        }

        // 3. Compute stdInv and update running stats
        j = 0;
#ifdef __ARM_NEON
        float32x4_t eps_v = vdupq_n_f32(eps);
        float32x4_t momentum_v = vdupq_n_f32(momentum);
        float32x4_t one_minus_mom_v = vdupq_n_f32(1.0f - momentum);
        for (; j + 3 < features; j += 4) {
            float32x4_t v_v = vld1q_f32(&var[j]);
            float32x4_t std_v = vsqrtq_f32(vaddq_f32(v_v, eps_v));
            float32x4_t std_inv_v = vdivq_f32(vdupq_n_f32(1.0f), std_v);
            vst1q_f32(&stdInv[j], std_inv_v);

            float32x4_t rm_v = vld1q_f32(&runMean[j]);
            float32x4_t rv_v = vld1q_f32(&runVar[j]);
            float32x4_t m_v = vld1q_f32(&mean[j]);

            rm_v = vaddq_f32(vmulq_f32(one_minus_mom_v, rm_v), vmulq_f32(momentum_v, m_v));
            rv_v = vaddq_f32(vmulq_f32(one_minus_mom_v, rv_v), vmulq_f32(momentum_v, v_v));

            vst1q_f32(&runMean[j], rm_v);
            vst1q_f32(&runVar[j], rv_v);
        }
#endif
        for (; j < features; ++j) {
            stdInv[j] = 1.0f / std::sqrt(var[j] + eps);
            runMean[j] = (1.0f - momentum) * runMean[j] + momentum * mean[j];
            runVar[j] = (1.0f - momentum) * runVar[j] + momentum * var[j];
        }

        // 4. Compute xHat and out
        ThreadPool::instance().parallelFor(0, batch, [in, out, mean, stdInv, xHat, gamma, beta, features](int start, int end) {
            for (int i = start; i < end; ++i) {
                int offset = i * features;
                int k = 0;
#ifdef __ARM_NEON
                for (; k + 3 < features; k += 4) {
                    float32x4_t in_v = vld1q_f32(&in[offset + k]);
                    float32x4_t m_v = vld1q_f32(&mean[k]);
                    float32x4_t std_inv_v = vld1q_f32(&stdInv[k]);
                    float32x4_t xhat_v = vmulq_f32(vsubq_f32(in_v, m_v), std_inv_v);
                    vst1q_f32(&xHat[offset + k], xhat_v);

                    float32x4_t g_v = vld1q_f32(&gamma[k]);
                    float32x4_t b_v = vld1q_f32(&beta[k]);
                    float32x4_t out_v = vaddq_f32(vmulq_f32(g_v, xhat_v), b_v);
                    vst1q_f32(&out[offset + k], out_v);
                }
#endif
                for (; k < features; ++k) {
                    xHat[offset + k] = (in[offset + k] - mean[k]) * stdInv[k];
                    out[offset + k] = gamma[k] * xHat[offset + k] + beta[k];
                }
            }
        });
    } else {
        std::vector<float> stdInvVal(features);
        int j = 0;
#ifdef __ARM_NEON
        float32x4_t eps_v = vdupq_n_f32(eps);
        for (; j + 3 < features; j += 4) {
            float32x4_t rv_v = vld1q_f32(&runVar[j]);
            float32x4_t std_v = vsqrtq_f32(vaddq_f32(rv_v, eps_v));
            vst1q_f32(&stdInvVal[j], vdivq_f32(vdupq_n_f32(1.0f), std_v));
        }
#endif
        for (; j < features; ++j) {
            stdInvVal[j] = 1.0f / std::sqrt(runVar[j] + eps);
        }

        ThreadPool::instance().parallelFor(0, batch, [in, out, xHat, runMean, stdInvVal, gamma, beta, features](int start, int end) {
            for (int i = start; i < end; ++i) {
                int offset = i * features;
                int k = 0;
#ifdef __ARM_NEON
                for (; k + 3 < features; k += 4) {
                    float32x4_t in_v = vld1q_f32(&in[offset + k]);
                    float32x4_t rm_v = vld1q_f32(&runMean[k]);
                    float32x4_t std_inv_v = vld1q_f32(&stdInvVal[k]);
                    float32x4_t xhat_v = vmulq_f32(vsubq_f32(in_v, rm_v), std_inv_v);
                    
                    if (xHat.data()) {
                        vst1q_f32(&xHat[offset + k], xhat_v);
                    }

                    float32x4_t g_v = vld1q_f32(&gamma[k]);
                    float32x4_t b_v = vld1q_f32(&beta[k]);
                    float32x4_t out_v = vaddq_f32(vmulq_f32(g_v, xhat_v), b_v);
                    vst1q_f32(&out[offset + k], out_v);
                }
#endif
                for (; k < features; ++k) {
                    float normX = (in[offset + k] - runMean[k]) * stdInvVal[k];
                    if (xHat.data()) {
                        xHat[offset + k] = normX;
                    }
                    out[offset + k] = gamma[k] * normX + beta[k];
                }
            }
        });
    }
}

void CPUBackend::batchNormBackward(std::span<const float> gradOut, std::span<const float> xHat,
                                   std::span<const float> gamma, std::span<const float> stdInv,
                                   std::span<float> gradIn, std::span<float> dGamma,
                                   std::span<float> dBeta, int batch, int features,
                                   bool training, std::span<const float> runVar, float eps) {
    std::memset(dGamma.data(), 0, features * sizeof(float));
    std::memset(dBeta.data(), 0, features * sizeof(float));

    for (int i = 0; i < batch; ++i) {
        int offset = i * features;
        int j = 0;
#ifdef __ARM_NEON
        for (; j + 3 < features; j += 4) {
            float32x4_t go_v = vld1q_f32(&gradOut[offset + j]);
            float32x4_t xh_v = vld1q_f32(&xHat[offset + j]);
            
            float32x4_t dg_v = vld1q_f32(&dGamma[j]);
            dg_v = vfmaq_f32(dg_v, go_v, xh_v);
            vst1q_f32(&dGamma[j], dg_v);

            float32x4_t db_v = vld1q_f32(&dBeta[j]);
            db_v = vaddq_f32(db_v, go_v);
            vst1q_f32(&dBeta[j], db_v);
        }
#endif
        for (; j < features; ++j) {
            dGamma[j] += gradOut[offset + j] * xHat[offset + j];
            dBeta[j] += gradOut[offset + j];
        }
    }

    if (training) {
        float invB = 1.0f / static_cast<float>(batch);
        ThreadPool::instance().parallelFor(0, batch, [gradOut, xHat, gamma, stdInv, gradIn, dGamma, dBeta, batch, features, invB](int start, int end) {
            for (int i = start; i < end; ++i) {
                int offset = i * features;
                int j = 0;
#ifdef __ARM_NEON
                float32x4_t batch_v = vdupq_n_f32(static_cast<float>(batch));
                float32x4_t invB_v = vdupq_n_f32(invB);
                for (; j + 3 < features; j += 4) {
                    float32x4_t go_v = vld1q_f32(&gradOut[offset + j]);
                    float32x4_t xh_v = vld1q_f32(&xHat[offset + j]);
                    float32x4_t g_v = vld1q_f32(&gamma[j]);
                    float32x4_t si_v = vld1q_f32(&stdInv[j]);
                    float32x4_t dg_v = vld1q_f32(&dGamma[j]);
                    float32x4_t db_v = vld1q_f32(&dBeta[j]);

                    float32x4_t term1 = vmulq_f32(batch_v, go_v);
                    float32x4_t term3 = vmulq_f32(xh_v, dg_v);

                    float32x4_t diff = vsubq_f32(vsubq_f32(term1, db_v), term3);
                    float32x4_t dx_v = vmulq_f32(vmulq_f32(g_v, si_v), vmulq_f32(invB_v, diff));
                    vst1q_f32(&gradIn[offset + j], dx_v);
                }
#endif
                for (; j < features; ++j) {
                    float term1 = static_cast<float>(batch) * gradOut[offset + j];
                    float term2 = dBeta[j];
                    float term3 = xHat[offset + j] * dGamma[j];
                    gradIn[offset + j] = gamma[j] * stdInv[j] * invB * (term1 - term2 - term3);
                }
            }
        });
    } else {
        ThreadPool::instance().parallelFor(0, batch, [gradOut, gamma, runVar, gradIn, features, eps](int start, int end) {
            for (int i = start; i < end; ++i) {
                int offset = i * features;
                int j = 0;
#ifdef __ARM_NEON
                float32x4_t eps_v = vdupq_n_f32(eps);
                for (; j + 3 < features; j += 4) {
                    float32x4_t rv_v = vld1q_f32(&runVar[j]);
                    float32x4_t std_v = vsqrtq_f32(vaddq_f32(rv_v, eps_v));
                    float32x4_t std_inv_v = vdivq_f32(vdupq_n_f32(1.0f), std_v);
                    float32x4_t go_v = vld1q_f32(&gradOut[offset + j]);
                    float32x4_t g_v = vld1q_f32(&gamma[j]);

                    float32x4_t dx_v = vmulq_f32(go_v, vmulq_f32(g_v, std_inv_v));
                    vst1q_f32(&gradIn[offset + j], dx_v);
                }
#endif
                for (; j < features; ++j) {
                    float stdInvVal = 1.0f / std::sqrt(runVar[j] + eps);
                    gradIn[offset + j] = gradOut[offset + j] * gamma[j] * stdInvVal;
                }
            }
        });
    }
}

// ── Optimizer kernels ──

void CPUBackend::sgdStep(std::span<float> param, std::span<const float> grad,
                         std::span<float> velocity, float lr, float momentum) {
    int N = param.size();
    ThreadPool::instance().parallelFor(0, N, [param, grad, velocity, lr, momentum](int start, int end) {
        int i = start;
        if (momentum > 0.0f) {
#ifdef __ARM_NEON
            float32x4_t mom_v = vdupq_n_f32(momentum);
            float32x4_t lr_v = vdupq_n_f32(lr);
            for (; i + 3 < end; i += 4) {
                float32x4_t p = vld1q_f32(&param[i]);
                float32x4_t g = vld1q_f32(&grad[i]);
                float32x4_t v = vld1q_f32(&velocity[i]);

                v = vfmaq_f32(g, mom_v, v);
                vst1q_f32(&velocity[i], v);

                p = vsubq_f32(p, vmulq_f32(lr_v, v));
                vst1q_f32(&param[i], p);
            }
#endif
            for (; i < end; ++i) {
                velocity[i] = momentum * velocity[i] + grad[i];
                param[i] -= lr * velocity[i];
            }
        } else {
#ifdef __ARM_NEON
            float32x4_t lr_v = vdupq_n_f32(lr);
            for (; i + 3 < end; i += 4) {
                float32x4_t p = vld1q_f32(&param[i]);
                float32x4_t g = vld1q_f32(&grad[i]);
                p = vsubq_f32(p, vmulq_f32(lr_v, g));
                vst1q_f32(&param[i], p);
            }
#endif
            for (; i < end; ++i) {
                param[i] -= lr * grad[i];
            }
        }
    });
}

void CPUBackend::adamStep(std::span<float> param, std::span<const float> grad,
                          std::span<float> m, std::span<float> v,
                          float lr, float b1, float b2, float eps,
                          float bc1, float bc2, int N) {
    ThreadPool::instance().parallelFor(0, N, [param, grad, m, v, lr, b1, b2, eps, bc1, bc2](int start, int end) {
        int j = start;
#ifdef __ARM_NEON
        float32x4_t b1_v = vdupq_n_f32(b1);
        float32x4_t one_minus_b1_v = vdupq_n_f32(1.0f - b1);
        float32x4_t b2_v = vdupq_n_f32(b2);
        float32x4_t one_minus_b2_v = vdupq_n_f32(1.0f - b2);
        float32x4_t lr_v = vdupq_n_f32(lr);
        float32x4_t eps_v = vdupq_n_f32(eps);
        float32x4_t bc1_v = vdupq_n_f32(bc1);
        float32x4_t bc2_v = vdupq_n_f32(bc2);

        for (; j + 3 < end; j += 4) {
            float32x4_t m_v = vld1q_f32(&m[j]);
            float32x4_t v_v = vld1q_f32(&v[j]);
            float32x4_t g_v = vld1q_f32(&grad[j]);
            float32x4_t p_v = vld1q_f32(&param[j]);

            m_v = vaddq_f32(vmulq_f32(b1_v, m_v), vmulq_f32(one_minus_b1_v, g_v));
            vst1q_f32(&m[j], m_v);

            v_v = vaddq_f32(vmulq_f32(b2_v, v_v), vmulq_f32(one_minus_b2_v, vmulq_f32(g_v, g_v)));
            vst1q_f32(&v[j], v_v);

            float32x4_t m_hat = vdivq_f32(m_v, bc1_v);
            float32x4_t v_hat = vdivq_f32(v_v, bc2_v);

            float32x4_t sqrt_v = vsqrtq_f32(v_hat);
            float32x4_t update = vdivq_f32(vmulq_f32(lr_v, m_hat), vaddq_f32(sqrt_v, eps_v));
            p_v = vsubq_f32(p_v, update);
            vst1q_f32(&param[j], p_v);
        }
#endif
        for (; j < end; ++j) {
            m[j] = b1 * m[j] + (1.0f - b1) * grad[j];
            v[j] = b2 * v[j] + (1.0f - b2) * grad[j] * grad[j];
            float m_hat = m[j] / bc1;
            float v_hat = v[j] / bc2;
            param[j] -= lr * m_hat / (std::sqrt(v_hat) + eps);
        }
    });
}

void CPUBackend::rmspropStep(std::span<float> param, std::span<const float> grad,
                             std::span<float> v, float lr, float alpha, float eps, int N) {
    ThreadPool::instance().parallelFor(0, N, [param, grad, v, lr, alpha, eps](int start, int end) {
        int j = start;
#ifdef __ARM_NEON
        float32x4_t alpha_v = vdupq_n_f32(alpha);
        float32x4_t one_minus_alpha_v = vdupq_n_f32(1.0f - alpha);
        float32x4_t lr_v = vdupq_n_f32(lr);
        float32x4_t eps_v = vdupq_n_f32(eps);

        for (; j + 3 < end; j += 4) {
            float32x4_t v_v = vld1q_f32(&v[j]);
            float32x4_t g_v = vld1q_f32(&grad[j]);
            float32x4_t p_v = vld1q_f32(&param[j]);

            v_v = vaddq_f32(vmulq_f32(alpha_v, v_v), vmulq_f32(one_minus_alpha_v, vmulq_f32(g_v, g_v)));
            vst1q_f32(&v[j], v_v);

            float32x4_t sqrt_v = vsqrtq_f32(v_v);
            float32x4_t update = vdivq_f32(vmulq_f32(lr_v, g_v), vaddq_f32(sqrt_v, eps_v));
            p_v = vsubq_f32(p_v, update);
            vst1q_f32(&param[j], p_v);
        }
#endif
        for (; j < end; ++j) {
            v[j] = alpha * v[j] + (1.0f - alpha) * grad[j] * grad[j];
            param[j] -= lr * grad[j] / (std::sqrt(v[j]) + eps);
        }
    });
}

void CPUBackend::adamwStep(std::span<float> param, std::span<const float> grad,
                           std::span<float> m, std::span<float> v,
                           float lr, float b1, float b2, float eps,
                           float bc1, float bc2, float weightDecay, int N) {
    ThreadPool::instance().parallelFor(0, N, [param, grad, m, v, lr, b1, b2, eps, bc1, bc2, weightDecay](int start, int end) {
        int j = start;
#ifdef __ARM_NEON
        float32x4_t b1_v = vdupq_n_f32(b1);
        float32x4_t one_minus_b1_v = vdupq_n_f32(1.0f - b1);
        float32x4_t b2_v = vdupq_n_f32(b2);
        float32x4_t one_minus_b2_v = vdupq_n_f32(1.0f - b2);
        float32x4_t lr_v = vdupq_n_f32(lr);
        float32x4_t eps_v = vdupq_n_f32(eps);
        float32x4_t bc1_v = vdupq_n_f32(bc1);
        float32x4_t bc2_v = vdupq_n_f32(bc2);
        float32x4_t decay_factor = vdupq_n_f32(1.0f - lr * weightDecay);

        for (; j + 3 < end; j += 4) {
            float32x4_t m_v = vld1q_f32(&m[j]);
            float32x4_t v_v = vld1q_f32(&v[j]);
            float32x4_t g_v = vld1q_f32(&grad[j]);
            float32x4_t p_v = vld1q_f32(&param[j]);

            m_v = vaddq_f32(vmulq_f32(b1_v, m_v), vmulq_f32(one_minus_b1_v, g_v));
            vst1q_f32(&m[j], m_v);

            v_v = vaddq_f32(vmulq_f32(b2_v, v_v), vmulq_f32(one_minus_b2_v, vmulq_f32(g_v, g_v)));
            vst1q_f32(&v[j], v_v);

            float32x4_t m_hat = vdivq_f32(m_v, bc1_v);
            float32x4_t v_hat = vdivq_f32(v_v, bc2_v);

            float32x4_t sqrt_v = vsqrtq_f32(v_hat);
            float32x4_t update = vdivq_f32(vmulq_f32(lr_v, m_hat), vaddq_f32(sqrt_v, eps_v));
            
            p_v = vsubq_f32(vmulq_f32(p_v, decay_factor), update);
            vst1q_f32(&param[j], p_v);
        }
#endif
        for (; j < end; ++j) {
            m[j] = b1 * m[j] + (1.0f - b1) * grad[j];
            v[j] = b2 * v[j] + (1.0f - b2) * grad[j] * grad[j];
            float m_hat = m[j] / bc1;
            float v_hat = v[j] / bc2;
            param[j] = param[j] * (1.0f - lr * weightDecay) - lr * m_hat / (std::sqrt(v_hat) + eps);
        }
    });
}

}  // namespace nn
