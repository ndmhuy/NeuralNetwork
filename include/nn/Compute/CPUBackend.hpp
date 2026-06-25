#pragma once

#include "nn/Compute/Backend.hpp"

namespace nn {

// Concrete Strategy: Naive scalar CPU implementation.
// Phase 2 will add NEON SIMD intrinsics to these same methods.
class CPUBackend : public Backend {
public:
    ~CPUBackend() override = default;

    void add(const float* a, const float* b, float* out, int n) override;
    void sub(const float* a, const float* b, float* out, int n) override;
    void mul(const float* a, const float* b, float* out, int n) override;
    void div(const float* a, const float* b, float* out, int n) override;

    void scalarMul(const float* a, float s, float* out, int n) override;
    void scalarAdd(const float* a, float s, float* out, int n) override;

    void matmul(const float* A, const float* B, float* C,
                int M, int K, int N) override;

    void applyFunc(const float* in, float* out, int n,
                   std::function<float(float)> func) override;

    std::string name() const override { return "CPUBackend"; }

    // Singleton access (global CPU backend instance)
    static CPUBackend& instance();
};

} // namespace nn
