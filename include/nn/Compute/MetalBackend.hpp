#pragma once

#include "nn/Compute/Backend.hpp"
#include <memory>
#include <span>

namespace nn {

// Forward declaration of Objective-C++ implementation details
struct MetalBackendImpl;

class MetalBackend : public Backend {
   public:
    MetalBackend();
    ~MetalBackend() override;

    // Element-wise operations
    void add(std::span<const float> a, std::span<const float> b, std::span<float> out) override;
    void sub(std::span<const float> a, std::span<const float> b, std::span<float> out) override;
    void mul(std::span<const float> a, std::span<const float> b, std::span<float> out) override;
    void div(std::span<const float> a, std::span<const float> b, std::span<float> out) override;

    // Scalar operations
    void scalarMul(std::span<const float> a, float s, std::span<float> out) override;
    void scalarAdd(std::span<const float> a, float s, std::span<float> out) override;

    // Matrix multiplication
    void matmul(std::span<const float> A, std::span<const float> B, std::span<float> C, int M, int K, int N) override;

    void relu(std::span<const float> in, std::span<float> out) override;
    void reluBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) override;

    void sigmoid(std::span<const float> in, std::span<float> out) override;
    void sigmoidBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) override;

    void tanh(std::span<const float> in, std::span<float> out) override;
    void tanhBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) override;

    void softmax(std::span<const float> in, std::span<float> out, int numClasses) override;
    void softmaxBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn,
                         int numClasses) override;

    std::string name() const override { return "MetalBackend"; }

   private:
    std::unique_ptr<MetalBackendImpl> impl_;
};

}  // namespace nn
