#pragma once

#include "nn/Tensor/Tensor.hpp"

namespace nn {

// Loss — abstract base class for loss functions (Loss layer pattern).
class Loss {
public:
    virtual ~Loss() = default;

    // Computes the scalar loss value given model predictions and targets.
    // If autograd is active, it attaches the corresponding GradFn to the output tensor.
    virtual Tensor forward(const Tensor& input, const Tensor& target) = 0;

    // Callable overload to make loss instances function like PyTorch criteria:
    // loss = criterion(input, target)
    Tensor operator()(const Tensor& input, const Tensor& target) {
        return forward(input, target);
    }
};

} // namespace nn
