#include "nn/Autograd/ModuleBackward.hpp"
#include "nn/Module/Layer.hpp"
#include <vector>

namespace nn {

ModuleBackward::ModuleBackward(Layer* module, Tensor input) : module_(module), input_(input) {}

std::vector<Tensor> ModuleBackward::backward(const Tensor& gradOutput) {
    Tensor gradInput = module_->backward(gradOutput);
    return {gradInput};
}

std::vector<Tensor> ModuleBackward::inputs() const {
    return {input_};
}

}  // namespace nn
