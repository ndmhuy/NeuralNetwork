#pragma once

#include "nn/Tensor/Tensor.hpp"
#include <vector>
#include <utility>

namespace nn {

// Abstract base class for all optimizers.
// In the C# Perceptron project, SGD was the only optimizer and it was a standalone class.
// Here we define an abstract Optimizer interface so we can add Adam in Phase 3.
class Optimizer {
public:
    explicit Optimizer(float lr) : lr_(lr) {}
    virtual ~Optimizer() = default;

    // Update parameters using their gradients.
    // Each pair is (parameter tensor*, gradient tensor*).
    virtual void step(const std::vector<std::pair<Tensor*, Tensor*>>& parameters) = 0;

    // Zero out all gradient tensors. Called before each training step
    // to prevent gradient accumulation across iterations.
    // In the C# project, this was done inline: grad.SubInPlace(grad, 1.0)
    // Here we provide a cleaner fill(0) approach.
    virtual void zeroGrad(const std::vector<std::pair<Tensor*, Tensor*>>& parameters) {
        for (auto& [param, grad] : parameters) {
            grad->fill(0.0f);
        }
    }

protected:
    float lr_;
};

} // namespace nn
