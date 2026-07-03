#pragma once

#include "nn/Loss/Loss.hpp"

namespace nn {

// CrossEntropyLoss — standard classification cross-entropy loss.
//
// In our architecture, the model's last layer is Activation::Softmax(),
// which outputs probability distributions (predictions).
// Therefore, CrossEntropyLoss expects:
//   - input: Softmax output probabilities [batchSize x numClasses]
//   - target: One-hot target labels [batchSize x numClasses]
//
// L = - (1 / batchSize) * sum_b sum_c (target_{b,c} * log(input_{b,c} + eps))
//
// Binds analytical gradient computation directly to the autograd graph:
// dL/dInput = - target / (input * batchSize)
class CrossEntropyLoss : public Loss {
public:
    Tensor forward(const Tensor& input, const Tensor& target) override;

    // Computes gradient of loss with respect to input (probabilities):
    // dL/dInput = - target / (input * batchSize) * gradOutput
    Tensor backward(const Tensor& input, const Tensor& target, const Tensor& gradOutput);
};

} // namespace nn
