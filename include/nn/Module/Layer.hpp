#pragma once

#include "nn/Tensor/Tensor.hpp"
#include "nn/Module/Module.hpp"

namespace nn {

// Template Method pattern base class for all neural network layers
class Layer : public Module {
   public:
    virtual ~Layer() = default;

    // Or just make them pure virtual as requested in TASKS.md
    Tensor forward(const Tensor& input) override = 0;
    virtual Tensor backward(const Tensor& gradOutput) = 0;
};

}  // namespace nn
