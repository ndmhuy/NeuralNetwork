#include "nn/Autograd/ArithmeticOps.hpp"

namespace nn {

// ── AddBackward ──

AddBackward::AddBackward(const Tensor& lhs, const Tensor& rhs) {
    // TODO: Initialize fields
}

std::vector<Tensor> AddBackward::backward(const Tensor& gradOutput) {
    // TODO: Implement the backward pass for addition
    // Hint: return {gradOutput, gradOutput}; // (Need to handle broadcasting if necessary)
    return {};
}


// ── SubBackward ──

SubBackward::SubBackward(const Tensor& lhs, const Tensor& rhs) {
    // TODO: Initialize fields
}

std::vector<Tensor> SubBackward::backward(const Tensor& gradOutput) {
    // TODO: Implement the backward pass for subtraction
    return {};
}


// ── MulBackward ──

MulBackward::MulBackward(const Tensor& lhs, const Tensor& rhs) {
    // TODO: Initialize fields
}

std::vector<Tensor> MulBackward::backward(const Tensor& gradOutput) {
    // TODO: Implement the backward pass for multiplication
    return {};
}

} // namespace nn
