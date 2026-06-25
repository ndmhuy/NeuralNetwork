#pragma once

#include "nn/Tensor/Tensor.hpp"

namespace nn {

class Vector; // Forward declaration

class Matrix : public Tensor {
public:
    // TODO: Implement constructors
    Matrix(int rows, int cols);

    // TODO: Implement matrix-specific accessors
    int rows() const;
    int cols() const;

    // TODO: Implement transpose
    Matrix transpose() const;

    // TODO: Implement determinant
    float determinant() const;

    // TODO: Implement view helpers
    Vector rowView(int i) const;
    Vector colView(int j) const;

    // TODO: Implement identity matrix factory
    static Matrix identity(int size);
};

// TODO: Implement matmul free function
// Tensor matmul(const Tensor& A, const Tensor& B);

} // namespace nn
