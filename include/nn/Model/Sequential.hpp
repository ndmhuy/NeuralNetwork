#pragma once

#include "nn/Layers/Layer.hpp"
#include <vector>
#include <memory>

namespace nn {

class Sequential : public Layer {
public:
    Sequential() = default;

    // TODO: Add layer to the sequence
    void add(std::unique_ptr<Layer> layer);

    // TODO: Implement forward pass through all layers
    Tensor forward(const Tensor& input) override;

    // TODO: Implement backward pass through all layers in reverse order
    Tensor backward(const Tensor& gradOutput) override;

    // TODO: Gather parameters from all layers
    std::vector<std::pair<Tensor*, Tensor*>> parameters() override;

private:
    std::vector<std::unique_ptr<Layer>> layers_;
};

} // namespace nn
