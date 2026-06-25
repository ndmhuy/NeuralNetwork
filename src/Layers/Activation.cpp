#include "nn/Layers/Activation.hpp"
#include <cmath>

namespace nn {

Activation::Activation(std::function<float(float)> f, std::function<float(float)> df)
    : func_(std::move(f)), funcDeriv_(std::move(df)), lastInput_({1}) {}

// ── Factory Methods ──
// These replace the giant switch/if-else blocks from C# Activation.cs.
// Each creates an Activation with a specific function and its derivative.

std::unique_ptr<Activation> Activation::ReLU() {
    auto f = [](float x) -> float { return x > 0.0f ? x : 0.0f; };
    auto df = [](float x) -> float { return x > 0.0f ? 1.0f : 0.0f; };
    return std::unique_ptr<Activation>(new Activation(f, df));
}

std::unique_ptr<Activation> Activation::Sigmoid() {
    auto f = [](float x) -> float {
        return 1.0f / (1.0f + std::exp(-x));
    };
    auto df = [](float x) -> float {
        float s = 1.0f / (1.0f + std::exp(-x));
        return s * (1.0f - s);
    };
    return std::unique_ptr<Activation>(new Activation(f, df));
}

std::unique_ptr<Activation> Activation::Tanh() {
    auto f = [](float x) -> float {
        return std::tanh(x);
    };
    auto df = [](float x) -> float {
        float t = std::tanh(x);
        return 1.0f - t * t;
    };
    return std::unique_ptr<Activation>(new Activation(f, df));
}

// ── Forward pass ──
// Applies the activation function element-wise to the input.
// Saves the input for use in the backward pass.

Tensor Activation::forward(const Tensor& input) {
    lastInput_ = input.clone();
    return input.apply(func_);
}

// ── Backward pass ──
// Element-wise: dL/dX = dL/dY * f'(X)
// Where X is the saved input from forward(), f' is the derivative.

Tensor Activation::backward(const Tensor& gradOutput) {
    // Compute f'(lastInput_) element-wise
    Tensor deriv = lastInput_.apply(funcDeriv_);
    // Hadamard product: gradOutput * deriv
    return gradOutput * deriv;
}

} // namespace nn
