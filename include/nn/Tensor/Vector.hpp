#pragma once

#include "nn/Tensor/Tensor.hpp"

namespace nn {

class Vector : public Tensor {
public:
    // TODO: Implement constructor
    explicit Vector(int dimension);

    // TODO: Implement dimension accessor
    int dimension() const;

    // TODO: Implement dot product
    static float dot(const Vector& A, const Vector& B);

    // TODO: Implement transpose (to column/row vector)
    Vector transpose() const;

    // TODO: Implement scale
    void scaleInPlace(float s);
};

} // namespace nn
