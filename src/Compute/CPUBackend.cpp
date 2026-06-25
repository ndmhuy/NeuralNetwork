#include "nn/Compute/CPUBackend.hpp"

namespace nn {

// ── Singleton ──
CPUBackend& CPUBackend::instance() {
    static CPUBackend backend;
    return backend;
}

// ── Element-wise arithmetic ──
// These are naive scalar loops. Phase 2 replaces the inner loops with ARM NEON
// intrinsics (float32x4_t) for 4× throughput on Apple M1.

void CPUBackend::add(const float* a, const float* b, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

void CPUBackend::sub(const float* a, const float* b, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = a[i] - b[i];
    }
}

void CPUBackend::mul(const float* a, const float* b, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = a[i] * b[i];
    }
}

void CPUBackend::div(const float* a, const float* b, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = a[i] / b[i];
    }
}

// ── Scalar operations ──

void CPUBackend::scalarMul(const float* a, float s, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = a[i] * s;
    }
}

void CPUBackend::scalarAdd(const float* a, float s, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = a[i] + s;
    }
}

// ── Matrix multiplication ──
// C[M x N] = A[M x K] * B[K x N]
// Naive triple loop (ijk order). Phase 2 replaces with tiled 32×32 + NEON.
// In the C# project, this was the % operator inside Matrix.cs.
// Here we use a named function and operate on raw pointers for decoupling.

void CPUBackend::matmul(const float* A, const float* B, float* C,
                        int M, int K, int N) {
    // Zero the output first
    for (int i = 0; i < M * N; ++i) {
        C[i] = 0.0f;
    }
    // Standard ijk matmul
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            float a_ik = A[i * K + k];
            for (int j = 0; j < N; ++j) {
                C[i * N + j] += a_ik * B[k * N + j];
            }
        }
    }
}

// ── Apply unary function ──

void CPUBackend::applyFunc(const float* in, float* out, int n,
                           std::function<float(float)> func) {
    for (int i = 0; i < n; ++i) {
        out[i] = func(in[i]);
    }
}

} // namespace nn
