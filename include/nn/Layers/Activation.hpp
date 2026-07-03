#pragma once

#include "nn/Module/Layer.hpp"
#include <memory>
#include <functional>

namespace nn {

enum class ActivationType {
    ReLU,
    Sigmoid,
    Tanh,
    Softmax
};

class Activation : public Layer {
public:
    // Factory methods
    static std::unique_ptr<Activation> ReLU();
    static std::unique_ptr<Activation> Sigmoid();
    static std::unique_ptr<Activation> Tanh();
    static std::unique_ptr<Activation> Softmax();

    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;

private:
    ActivationType type_;
    Tensor lastInput_;
    Tensor lastOutput_;

    // Private constructor used by factories
    explicit Activation(ActivationType type);
};

} // namespace nn
