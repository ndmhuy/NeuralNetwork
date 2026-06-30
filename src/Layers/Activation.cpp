#include "nn/Layers/Activation.hpp"
#include <cmath>

#include "nn/Core/Device.hpp"
#include <span>

namespace nn {

Activation::Activation(ActivationType type)
    : type_(type), lastInput_({1}), lastOutput_({1}) {}

// ── Factory Methods ──

std::unique_ptr<Activation> Activation::ReLU() {
    return std::unique_ptr<Activation>(new Activation(ActivationType::ReLU));
}

std::unique_ptr<Activation> Activation::Sigmoid() {
    return std::unique_ptr<Activation>(new Activation(ActivationType::Sigmoid));
}

std::unique_ptr<Activation> Activation::Tanh() {
    return std::unique_ptr<Activation>(new Activation(ActivationType::Tanh));
}

std::unique_ptr<Activation> Activation::Softmax() {
    return std::unique_ptr<Activation>(new Activation(ActivationType::Softmax));
}

// ── Forward pass ──

Tensor Activation::forward(const Tensor& input) {
    lastInput_ = input.clone();
    Tensor output(input.shape());
    
    std::span<const float> in_span(input.rawData(), input.size());
    std::span<float> out_span(output.rawData(), output.size());

    switch (type_) {
        case ActivationType::ReLU:
            Device::activeBackend()->relu(in_span, out_span);
            break;
        case ActivationType::Sigmoid:
            Device::activeBackend()->sigmoid(in_span, out_span);
            break;
        case ActivationType::Tanh:
            Device::activeBackend()->tanh(in_span, out_span);
            break;
        case ActivationType::Softmax:
            Device::activeBackend()->softmax(in_span, out_span, input.shape().back());
            lastOutput_ = output.clone();
            break;
    }
    return output;
}

// ── Backward pass ──

Tensor Activation::backward(const Tensor& gradOutput) {
    Tensor gradInput(gradOutput.shape());
    
    std::span<const float> in_span(lastInput_.rawData(), lastInput_.size());
    std::span<const float> go_span(gradOutput.rawData(), gradOutput.size());
    std::span<float> gi_span(gradInput.rawData(), gradInput.size());

    switch (type_) {
        case ActivationType::ReLU:
            Device::activeBackend()->reluBackward(in_span, go_span, gi_span);
            break;
        case ActivationType::Sigmoid:
            Device::activeBackend()->sigmoidBackward(in_span, go_span, gi_span);
            break;
        case ActivationType::Tanh:
            Device::activeBackend()->tanhBackward(in_span, go_span, gi_span);
            break;
        case ActivationType::Softmax: {
            std::span<const float> out_span(lastOutput_.rawData(), lastOutput_.size());
            // Pass lastOutput_ instead of lastInput_ for Softmax backward
            Device::activeBackend()->softmaxBackward(out_span, go_span, gi_span, gradOutput.shape().back());
            break;
        }
    }
    return gradInput;
}

} // namespace nn
