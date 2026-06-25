#pragma once

#include <string>

namespace nn {

class Tensor; // Forward declaration

class Backend {
public:
    virtual ~Backend() = default;

    // TODO: Implement pure virtual math methods
    virtual void add(const Tensor& a, const Tensor& b, Tensor& out, int n) = 0;
    // virtual void sub(const Tensor& a, const Tensor& b, Tensor& out, int n) = 0;
    // virtual void mul(const Tensor& a, const Tensor& b, Tensor& out, int n) = 0;
    // virtual void div(const Tensor& a, const Tensor& b, Tensor& out, int n) = 0;
    // virtual void scalarMul(const Tensor& a, float s, Tensor& out, int n) = 0;
    
    // virtual void matmul(const Tensor& A, const Tensor& B, Tensor& C, int M, int K, int N) = 0;
    
    virtual std::string name() const = 0;
};

} // namespace nn
