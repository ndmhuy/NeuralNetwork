#pragma once

#include "nn/Module/Layer.hpp"
#include <vector>
#include <memory>

namespace nn {

class Sequential : public Layer {
public:
    Sequential() = default;

    // Add layer to the sequence and register as submodule
    void add(std::unique_ptr<Layer> layer);

    // Implement forward pass through all layers
    Tensor forward(const Tensor& input) override;

    // Implement backward pass through all layers in reverse order
    Tensor backward(const Tensor& gradOutput) override;

private:
    std::vector<std::unique_ptr<Layer>> layers_;
};

} // namespace nn
