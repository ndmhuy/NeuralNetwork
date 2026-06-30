#include "nn/Autograd/MatMulBackward.hpp"
#include "nn/Tensor/Matrix.hpp"

namespace nn {

MatMulBackward::MatMulBackward(const Tensor& lhs, const Tensor& rhs) {
    // TODO: Initialize fields (Hint: you need the original tensors to compute gradients)
}

std::vector<Tensor> MatMulBackward::backward(const Tensor& gradOutput) {
    // TODO: Implement the backward pass for matrix multiplication
    // Hint: dL/dW = X^T * dL/dY  and  dL/dX = dL/dY * W^T
    return {};
}

} // namespace nn
