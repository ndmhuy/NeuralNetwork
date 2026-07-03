#pragma once

#include "nn/Loss/Loss.hpp"

namespace nn {

// MSELoss — Mean Squared Error loss:
// L = (1 / 2N) * sum((input - target)^2)
//
// Binds analytical gradient computation directly to the autograd graph
// using a custom backward closure wrapped in ModuleBackward.
class MSELoss : public Loss {
public:
    Tensor forward(const Tensor& input, const Tensor& target) override;

    // Computes gradient of loss with respect to input:
    // dL/dInput = (input - target) / input.size()
    Tensor backward(const Tensor& input, const Tensor& target, const Tensor& gradOutput);
};

} // namespace nn
