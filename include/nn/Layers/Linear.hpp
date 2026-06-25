#pragma once

#include "nn/Layers/Layer.hpp"
#include "nn/Tensor/Tensor.hpp"

namespace nn {

class Linear : public Layer {
public:
    // Constructor: creates weights [inputSize x outputSize] and bias [1 x outputSize]
    // Uses Xavier initialization for weights, zeros for bias
    Linear(int inputSize, int outputSize);

    // Forward: Y = X * W + b  where X is [batch x inputSize]
    Tensor forward(const Tensor& input) override;

    // Backward: computes dL/dW, dL/db, returns dL/dX
    Tensor backward(const Tensor& gradOutput) override;

    // Returns (parameter, gradient) pairs for optimizer
    std::vector<std::pair<Tensor*, Tensor*>> parameters() override;

private:
    Tensor weights_;       // [inputSize x outputSize]
    Tensor bias_;          // [1 x outputSize]

    Tensor weightGrad_;    // [inputSize x outputSize]
    Tensor biasGrad_;      // [1 x outputSize]

    Tensor lastInput_;     // saved for backward pass
};

} // namespace nn
