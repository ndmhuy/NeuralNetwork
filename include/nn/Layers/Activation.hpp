#pragma once

#include "nn/Layers/Layer.hpp"
#include <memory>
#include <functional>

namespace nn {

class Activation : public Layer {
public:
    // Factory methods
    static std::unique_ptr<Activation> ReLU();
    static std::unique_ptr<Activation> Sigmoid();
    static std::unique_ptr<Activation> Tanh();

    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;

private:
    // TODO: Define internal storage for activation function and its derivative
    std::function<float(float)> func_;
    std::function<float(float)> funcDeriv_;
    Tensor lastInput_;

    // Private constructor used by factories
    Activation(std::function<float(float)> f, std::function<float(float)> df);
};

} // namespace nn
