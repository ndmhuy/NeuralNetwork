#pragma once

#include "nn/Tensor/Tensor.hpp"
#include <vector>
#include <utility>

namespace nn {

// Template Method pattern base class for all neural network layers
class Layer {
public:
    virtual ~Layer() = default;

    // TODO: Implement non-virtual forward/backward that call protected virtual methods?
    // Or just make them pure virtual as requested in TASKS.md
    virtual Tensor forward(const Tensor& input) = 0;
    virtual Tensor backward(const Tensor& gradOutput) = 0;

    // TODO: Implement parameter retrieval for optimizer
    virtual std::vector<std::pair<Tensor*, Tensor*>> parameters() {
        return {};
    }

    // TODO: Implement training mode switch
    void setTraining(bool mode) {
        training_ = mode;
    }

protected:
    bool training_{true};
};

} // namespace nn
