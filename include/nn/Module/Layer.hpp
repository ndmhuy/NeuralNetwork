#pragma once

#include "nn/Tensor/Tensor.hpp"
#include "nn/Module/Module.hpp"
#include <vector>
#include <utility>

namespace nn {

// Template Method pattern base class for all neural network layers
class Layer : public Module {
   public:
    virtual ~Layer() = default;

    // TODO: Implement non-virtual forward/backward that call protected virtual methods?
    // Or just make them pure virtual as requested in TASKS.md
    Tensor forward(const Tensor& input) override = 0;
    virtual Tensor backward(const Tensor& gradOutput) = 0;

    // Default implementation retrieves parameters from Module submodule registration
    std::vector<Tensor*> parameters() override { return Module::parameters(); }

    // TODO: Implement training mode switch
    void setTraining(bool mode) { training_ = mode; }

   protected:
    bool training_{true};
};

}  // namespace nn
