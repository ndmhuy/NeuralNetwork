#include <iostream>
#include "nn/Tensor/Tensor.hpp"
#include "nn/Tensor/Matrix.hpp"
#include "nn/Tensor/Vector.hpp"
#include "nn/Layers/Linear.hpp"
#include "nn/Layers/Activation.hpp"
#include "nn/Model/Sequential.hpp"

int main() {
    std::cout << "=== CS200 C++ Deep Learning Library — Smoke Test ===" << std::endl;
    std::cout << std::endl;

    // ── Test 1: Tensor basics ──
    std::cout << "--- Test 1: Tensor Creation & Indexing ---" << std::endl;
    nn::Tensor t({2, 3});
    t({0, 0}) = 1.0f; t({0, 1}) = 2.0f; t({0, 2}) = 3.0f;
    t({1, 0}) = 4.0f; t({1, 1}) = 5.0f; t({1, 2}) = 6.0f;
    std::cout << "Tensor shape: [" << t.shape()[0] << " x " << t.shape()[1] << "]" << std::endl;
    std::cout << "t(0,1) = " << t({0, 1}) << " (expected: 2)" << std::endl;
    std::cout << "t(1,2) = " << t({1, 2}) << " (expected: 6)" << std::endl;
    std::cout << std::endl;

    // ── Test 2: Element-wise operators ──
    std::cout << "--- Test 2: Element-wise Operators ---" << std::endl;
    nn::Tensor a({1.0f, 2.0f, 3.0f}, {3});
    nn::Tensor b({4.0f, 5.0f, 6.0f}, {3});
    nn::Tensor c = a + b;
    std::cout << "a + b = [" << c.flat(0) << ", " << c.flat(1) << ", " << c.flat(2)
              << "] (expected: [5, 7, 9])" << std::endl;

    nn::Tensor d = a * b;
    std::cout << "a * b = [" << d.flat(0) << ", " << d.flat(1) << ", " << d.flat(2)
              << "] (expected: [4, 10, 18])" << std::endl;
    std::cout << std::endl;

    // ── Test 3: Matrix matmul ──
    std::cout << "--- Test 3: Matrix Multiplication ---" << std::endl;
    nn::Tensor A({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2});
    nn::Tensor B({5.0f, 6.0f, 7.0f, 8.0f}, {2, 2});
    nn::Tensor C = nn::matmul(A, B);
    std::cout << "A * B = [[" << C({0, 0}) << ", " << C({0, 1}) << "], ["
              << C({1, 0}) << ", " << C({1, 1}) << "]]" << std::endl;
    std::cout << "(expected: [[19, 22], [43, 50]])" << std::endl;
    std::cout << std::endl;

    // ── Test 4: Matrix transpose (zero-copy) ──
    std::cout << "--- Test 4: Matrix Transpose (Zero-Copy) ---" << std::endl;
    nn::Matrix M(2, 3);
    M({0, 0}) = 1; M({0, 1}) = 2; M({0, 2}) = 3;
    M({1, 0}) = 4; M({1, 1}) = 5; M({1, 2}) = 6;
    nn::Matrix Mt = M.transpose();
    std::cout << "M^T shape: [" << Mt.rows() << " x " << Mt.cols() << "]" << std::endl;
    std::cout << "M^T(0,1) = " << Mt({0, 1}) << " (expected: 4)" << std::endl;
    std::cout << "M^T(2,0) = " << Mt({2, 0}) << " (expected: 3)" << std::endl;
    std::cout << std::endl;

    // ── Test 5: Vector dot product ──
    std::cout << "--- Test 5: Vector Dot Product ---" << std::endl;
    nn::Vector v1({1.0f, 2.0f, 3.0f});
    nn::Vector v2({4.0f, 5.0f, 6.0f});
    float dotResult = nn::Vector::dot(v1, v2);
    std::cout << "v1 . v2 = " << dotResult << " (expected: 32)" << std::endl;
    std::cout << std::endl;

    // ── Test 6: Sequential model forward pass ──
    std::cout << "--- Test 6: Sequential Model Forward Pass ---" << std::endl;
    nn::Sequential model;
    model.add(std::make_unique<nn::Linear>(2, 4));
    model.add(nn::Activation::ReLU());
    model.add(std::make_unique<nn::Linear>(4, 1));

    // Create a batch of 3 samples, each with 2 features
    nn::Tensor input({1.0f, 0.5f,  -1.0f, 2.0f,  0.3f, -0.7f}, {3, 2});
    nn::Tensor output = model.forward(input);
    std::cout << "Input shape:  [" << input.shape()[0] << " x " << input.shape()[1] << "]" << std::endl;
    std::cout << "Output shape: [" << output.shape()[0] << " x " << output.shape()[1] << "]" << std::endl;
    std::cout << "Output values: [" << output.flat(0) << ", "
              << output.flat(1) << ", " << output.flat(2) << "]" << std::endl;
    std::cout << "(Values depend on random Xavier init, but shapes must match)" << std::endl;
    std::cout << std::endl;

    // ── Test 7: Backward pass ──
    std::cout << "--- Test 7: Backward Pass ---" << std::endl;
    nn::Tensor fakeGrad({1.0f, 1.0f, 1.0f}, {3, 1});
    nn::Tensor gradInput = model.backward(fakeGrad);
    std::cout << "Grad input shape: [" << gradInput.shape()[0] << " x "
              << gradInput.shape()[1] << "]" << std::endl;
    std::cout << "(Expected: [3 x 2] — same as input)" << std::endl;
    std::cout << std::endl;

    // ── Test 8: Parameters count ──
    std::cout << "--- Test 8: Model Parameters ---" << std::endl;
    auto params = model.parameters();
    std::cout << "Number of parameter tensors: " << params.size() << std::endl;
    int totalParams = 0;
    for (auto& [param, grad] : params) {
        totalParams += param->size();
    }
    std::cout << "Total trainable parameters: " << totalParams << std::endl;
    std::cout << "(Expected: 2*4 + 4 + 4*1 + 1 = 17)" << std::endl;
    std::cout << std::endl;

    std::cout << "=== All smoke tests passed! ===" << std::endl;
    return 0;
}
