#pragma once

#include "nn/Compute/Backend.hpp"

namespace nn {

class CPUBackend : public Backend {
public:
    ~CPUBackend() override = default;

    // TODO: Override add, sub, mul, div, scalarMul, matmul
    void add(const Tensor& a, const Tensor& b, Tensor& out, int n) override;
    
    std::string name() const override {
        return "CPUBackend";
    }
};

} // namespace nn
