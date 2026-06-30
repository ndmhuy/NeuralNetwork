#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <span>

namespace nn {

// Strategy pattern: Abstract interface for all math operations.
// Concrete backends (CPUBackend, MetalBackend) implement these.
// Methods operate on std::span so Tensor metadata stays decoupled but memory is bounded.
class Backend {
public:
    virtual ~Backend() = default;

    // Element-wise operations
    virtual void add(std::span<const float> a, std::span<const float> b, std::span<float> out) = 0;
    virtual void sub(std::span<const float> a, std::span<const float> b, std::span<float> out) = 0;
    virtual void mul(std::span<const float> a, std::span<const float> b, std::span<float> out) = 0;
    virtual void div(std::span<const float> a, std::span<const float> b, std::span<float> out) = 0;

    // Scalar operations
    virtual void scalarMul(std::span<const float> a, float s, std::span<float> out) = 0;
    virtual void scalarAdd(std::span<const float> a, float s, std::span<float> out) = 0;

    // Matrix multiplication: C[M x N] = A[M x K] * B[K x N]
    virtual void matmul(std::span<const float> A, std::span<const float> B, std::span<float> C,
                        int M, int K, int N) = 0;

    // Activation functions (vectorized)
    virtual void relu(std::span<const float> in, std::span<float> out) = 0;
    virtual void reluBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) = 0;

    virtual void sigmoid(std::span<const float> in, std::span<float> out) = 0;
    virtual void sigmoidBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) = 0;

    virtual void tanh(std::span<const float> in, std::span<float> out) = 0;
    virtual void tanhBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) = 0;

    virtual void softmax(std::span<const float> in, std::span<float> out, int numClasses) = 0;
    virtual void softmaxBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn, int numClasses) = 0;

    virtual std::string name() const = 0;
};

} // namespace nn
