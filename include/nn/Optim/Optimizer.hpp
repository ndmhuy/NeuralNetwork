#pragma once

#include "nn/Tensor/Tensor.hpp"
#include <vector>
#include <utility>

namespace nn {

class Optimizer {
public:
    explicit Optimizer(float lr) : lr_(lr) {}
    virtual ~Optimizer() = default;

    // TODO: Update parameters using their gradients
    virtual void step(const std::vector<std::pair<Tensor*, Tensor*>>& parameters) = 0;

    // TODO: Zero out all gradients
    virtual void zeroGrad(const std::vector<std::pair<Tensor*, Tensor*>>& parameters) {
        // Implement generic zero gradient
    }

protected:
    float lr_;
};

} // namespace nn
