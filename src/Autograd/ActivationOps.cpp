#include "nn/Autograd/ActivationOps.hpp"

namespace nn {

// ── ReluBackward ──
ReluBackward::ReluBackward(const Tensor& input, const Tensor& output) {
    // TODO: Initialize fields
}
std::vector<Tensor> ReluBackward::backward(const Tensor& gradOutput) {
    // TODO: Implement
    return {};
}

// ── SigmoidBackward ──
SigmoidBackward::SigmoidBackward(const Tensor& input, const Tensor& output) {
    // TODO: Initialize fields
}
std::vector<Tensor> SigmoidBackward::backward(const Tensor& gradOutput) {
    // TODO: Implement
    return {};
}

// ── TanhBackward ──
TanhBackward::TanhBackward(const Tensor& input, const Tensor& output) {
    // TODO: Initialize fields
}
std::vector<Tensor> TanhBackward::backward(const Tensor& gradOutput) {
    // TODO: Implement
    return {};
}

// ── SoftmaxBackward ──
SoftmaxBackward::SoftmaxBackward(const Tensor& input, const Tensor& output) {
    // TODO: Initialize fields
}
std::vector<Tensor> SoftmaxBackward::backward(const Tensor& gradOutput) {
    // TODO: Implement
    return {};
}

} // namespace nn
