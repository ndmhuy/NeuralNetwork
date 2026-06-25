#pragma once

#include <cstddef>
#include <functional>
#include <string>

namespace nn {

// Strategy pattern: Abstract interface for all math operations.
// Concrete backends (CPUBackend, MetalBackend) implement these.
// All methods operate on raw float pointers so Tensor metadata stays decoupled.
class Backend {
public:
    virtual ~Backend() = default;

    // Element-wise operations on flat data pointers
    virtual void add(const float* a, const float* b, float* out, int n) = 0;
    virtual void sub(const float* a, const float* b, float* out, int n) = 0;
    virtual void mul(const float* a, const float* b, float* out, int n) = 0;
    virtual void div(const float* a, const float* b, float* out, int n) = 0;

    // Scalar operations
    virtual void scalarMul(const float* a, float s, float* out, int n) = 0;
    virtual void scalarAdd(const float* a, float s, float* out, int n) = 0;

    // Matrix multiplication: C[M x N] = A[M x K] * B[K x N]
    virtual void matmul(const float* A, const float* B, float* C,
                        int M, int K, int N) = 0;

    // Apply a unary function element-wise
    virtual void applyFunc(const float* in, float* out, int n,
                           std::function<float(float)> func) = 0;

    virtual std::string name() const = 0;
};

} // namespace nn
