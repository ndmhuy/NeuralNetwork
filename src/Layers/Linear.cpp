#include "nn/Layers/Linear.hpp"
#include "nn/Tensor/Matrix.hpp"
#include "nn/Core/Device.hpp"
#include <cmath>
#include <random>
#include <span>

namespace nn {

// ── Constructor with Xavier Initialization ──
// In C#, the Perceptron project used System.Random with a hardcoded seed.
// Here we use the modern C++ <random> library: std::mt19937 (Mersenne Twister)
// with std::normal_distribution for proper Gaussian sampling.
//
// Xavier init: stddev = sqrt(2.0 / (fan_in + fan_out))
// This keeps the signal variance stable across layers during both forward
// and backward passes, preventing vanishing/exploding gradients.

Linear::Linear(int inputSize, int outputSize)
    : weights_({inputSize, outputSize}),
      bias_({1, outputSize}),
      weightGrad_({inputSize, outputSize}),
      biasGrad_({1, outputSize}),
      lastInput_({1}) {
    // Xavier initialization
    float stddev = std::sqrt(2.0f / static_cast<float>(inputSize + outputSize));
    std::mt19937 gen(42);  // Fixed seed for reproducibility
    std::normal_distribution<float> dist(0.0f, stddev);

    float* w = weights_.rawData();
    for (int i = 0; i < weights_.size(); ++i) {
        w[i] = dist(gen);
    }
    // Bias initialized to zero (standard practice)
}

// ── Forward pass ──
// Y = X * W + b
// X is [batch x inputSize], W is [inputSize x outputSize], b is [1 x outputSize]
// Output is [batch x outputSize]
//
// In the C# project, this was done with the % operator for matmul.
// Here we use the free function matmul() which delegates to CPUBackend.

Tensor Linear::forward(const Tensor& input) {
    // Save input for backward pass
    lastInput_ = input.clone();

    // Matrix multiply: [batch x in] * [in x out] = [batch x out]
    Tensor output = matmul(input, weights_);

    // Add bias (broadcast across batch dimension)
    // bias_ is [1 x out], output is [batch x out]
    int batch = output.shape()[0];
    int outSize = output.shape()[1];
    float* outPtr = output.rawData();
    const float* biasPtr = bias_.rawData();
    for (int i = 0; i < batch; ++i) {
        Device::activeBackend()->add(
            std::span<const float>(outPtr + i * outSize, outSize),
            std::span<const float>(biasPtr, outSize),
            std::span<float>(outPtr + i * outSize, outSize));
    }

    return output;
}

// ── Backward pass ──
// Given dL/dY (gradOutput), compute:
//   dL/dW = X^T * dL/dY
//   dL/db = sum over batch of dL/dY
//   dL/dX = dL/dY * W^T  (returned for previous layer)
//
// Optimization: uses Matrix::transpose() (zero-copy view with swapped strides)
// instead of the old manual transpose loops. The contiguous copy needed for
// matmul() is handled automatically by clone() inside matmul's contiguity check,
// or we can make the input contiguous explicitly before passing to matmul.

Tensor Linear::backward(const Tensor& gradOutput) {
    int batch = lastInput_.shape()[0];
    int inSize = lastInput_.shape()[1];
    int outSize = gradOutput.shape()[1];

    // dL/dW = X^T * dL/dY  [inSize x batch] * [batch x outSize] = [inSize x outSize]
    // Matrix::transpose() is zero-copy (swaps strides only).
    // We need a contiguous copy for matmul since CPUBackend assumes row-major layout.
    Matrix inputM = Matrix::fromTensor(lastInput_);
    Tensor inputT = inputM.transpose().contiguous();
    weightGrad_ = matmul(inputT, gradOutput);

    // dL/db = sum of gradOutput along batch dimension  [1 x outSize]
    biasGrad_.fill(0.0f);
    float* bgPtr = biasGrad_.rawData();
    const float* goPtr = gradOutput.rawData();
    for (int i = 0; i < batch; ++i) {
        Device::activeBackend()->add(
            std::span<const float>(bgPtr, outSize),
            std::span<const float>(goPtr + i * outSize, outSize),
            std::span<float>(bgPtr, outSize));
    }

    // dL/dX = dL/dY * W^T  [batch x outSize] * [outSize x inSize] = [batch x inSize]
    Matrix weightsM = Matrix::fromTensor(weights_);
    Tensor weightsT = weightsM.transpose().contiguous();
    Tensor gradInput = matmul(gradOutput, weightsT);

    return gradInput;
}

// ── Parameters ──
// Returns pairs of (parameter, gradient) for the optimizer to update.

std::vector<std::pair<Tensor*, Tensor*>> Linear::parameters() {
    return {
        {&weights_, &weightGrad_},
        {&bias_, &biasGrad_}
    };
}

} // namespace nn
