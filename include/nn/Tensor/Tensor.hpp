#pragma once

#include "nn/Tensor/Storage.hpp"
#include <vector>
#include <memory>

namespace nn {

class Backend; // Forward declaration
class GradFn;  // Forward declaration

class Tensor {
public:
    // TODO: Implement constructors
    explicit Tensor(std::vector<int> shape);
    Tensor(std::vector<float> data, std::vector<int> shape);
    
    // Copy and Move semantics
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&& other) noexcept = default;
    Tensor& operator=(Tensor&& other) noexcept = default;
    
    virtual ~Tensor() = default;

    // TODO: Implement basic accessors
    int rank() const;
    int size() const;
    const std::vector<int>& shape() const;
    
    // TODO: Implement indexing
    float& operator()(std::initializer_list<int> indices);
    float operator()(std::initializer_list<int> indices) const;

    // TODO: Implement reshaping and views
    Tensor reshape(std::vector<int> newShape) const;
    Tensor view(std::vector<int> newShape) const;
    Tensor clone() const;

    // TODO: Implement raw data access
    float* rawData();
    const float* rawData() const;

protected:
    std::shared_ptr<Storage> storage_;
    std::vector<int> shape_;
    std::vector<int> strides_;
    int offset_{0};
    
    bool requiresGrad_{false};
    std::unique_ptr<Tensor> grad_;
    std::shared_ptr<GradFn> gradFn_;
    
    Backend* backend_{nullptr};
};

} // namespace nn
