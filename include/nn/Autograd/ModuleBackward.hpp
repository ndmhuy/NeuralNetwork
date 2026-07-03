#pragma once

#include "nn/Autograd/GradFn.hpp"
#include "nn/Tensor/Tensor.hpp"

namespace nn {

class Layer;

class ModuleBackward : public GradFn {
   public:
    ModuleBackward(Layer* module, Tensor input);

    std::string name() const override { return "ModuleBackward"; }
    std::vector<Tensor> backward(const Tensor& gradOutput) override;
    std::vector<Tensor> inputs() const override;

   private:
    Layer* module_;
    Tensor input_;
};

}  // namespace nn