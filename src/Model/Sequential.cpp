#include "nn/Model/Sequential.hpp"

namespace nn {

// ── Add layer ──
// Takes ownership of the layer via unique_ptr (no object slicing).

void Sequential::add(std::unique_ptr<Layer> layer) {
    layers_.push_back(std::move(layer));
}

// ── Forward pass (Chain of Responsibility) ──
// Data flows through each layer sequentially: Layer1 → Layer2 → ... → LayerN.
// This is identical in concept to C# NeuralNetwork.Predict(),
// but uses polymorphic dispatch via unique_ptr instead of casting.

Tensor Sequential::forward(const Tensor& input) {
    Tensor current = input;
    for (auto& layer : layers_) {
        current = layer->forward(current);
    }
    return current;
}

// ── Backward pass (Reverse Chain of Responsibility) ──
// Gradient flows backward: LayerN → ... → Layer2 → Layer1.
// Each layer computes its own parameter gradients and returns dL/dInput.

Tensor Sequential::backward(const Tensor& gradOutput) {
    Tensor grad = gradOutput;
    for (int i = static_cast<int>(layers_.size()) - 1; i >= 0; --i) {
        grad = layers_[i]->backward(grad);
    }
    return grad;
}

// ── Parameters ──
// Collects all (parameter, gradient) pairs from all layers.
// The optimizer iterates over these to update weights.

std::vector<std::pair<Tensor*, Tensor*>> Sequential::parameters() {
    std::vector<std::pair<Tensor*, Tensor*>> allParams;
    for (auto& layer : layers_) {
        auto layerParams = layer->parameters();
        allParams.insert(allParams.end(), layerParams.begin(), layerParams.end());
    }
    return allParams;
}

} // namespace nn
