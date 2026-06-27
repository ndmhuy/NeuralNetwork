#pragma once

#include "nn/Compute/Backend.hpp"
#include <memory>

namespace nn {

// Forward declaration of Objective-C++ implementation details
struct MetalBackendImpl;

class MetalBackend : public Backend {
public:
    MetalBackend();
    ~MetalBackend() override;

    // Element-wise operations
    void add(const float* a, const float* b, float* out, int n) override;
    void sub(const float* a, const float* b, float* out, int n) override;
    void mul(const float* a, const float* b, float* out, int n) override;
    void div(const float* a, const float* b, float* out, int n) override;

    // Scalar operations
    void scalarMul(const float* a, float s, float* out, int n) override;
    void scalarAdd(const float* a, float s, float* out, int n) override;

    // Matrix multiplication
    void matmul(const float* A, const float* B, float* C,
                int M, int K, int N) override;

    // Apply a unary function element-wise
    void applyFunc(const float* in, float* out, int n,
                   std::function<float(float)> func) override;

    std::string name() const override { return "MetalBackend"; }

private:
    std::unique_ptr<MetalBackendImpl> impl_;
};

} // namespace nn
