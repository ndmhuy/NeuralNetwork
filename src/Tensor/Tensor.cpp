#include "nn/Tensor/Tensor.hpp"
#include "nn/Compute/CPUBackend.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace nn {

// ── Static helpers ──

std::vector<int> Tensor::computeStrides(const std::vector<int>& shape) {
    // Row-major (C-contiguous) strides.
    // For shape {2, 3, 4}: strides = {12, 4, 1}
    // stride[i] = product of shape[i+1] * shape[i+2] * ... * shape[N-1]
    std::vector<int> strides(shape.size());
    if (shape.empty()) return strides;

    strides.back() = 1;
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

int Tensor::computeSize(const std::vector<int>& shape) {
    if (shape.empty()) return 0;
    return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
}

// ── Constructors ──

Tensor::Tensor(std::vector<int> shape)
    : shape_(std::move(shape)),
      strides_(computeStrides(shape_)),
      offset_(0) {
    int totalSize = computeSize(shape_);
    storage_ = std::make_shared<Storage>(totalSize);
}

Tensor::Tensor(std::vector<float> data, std::vector<int> shape)
    : shape_(std::move(shape)),
      strides_(computeStrides(shape_)),
      offset_(0) {
    int totalSize = computeSize(shape_);
    if (static_cast<int>(data.size()) != totalSize) {
        throw std::invalid_argument("Data size does not match shape");
    }
    storage_ = std::make_shared<Storage>(totalSize);
    // Copy data into aligned storage
    float* dst = storage_->data();
    for (int i = 0; i < totalSize; ++i) {
        dst[i] = data[i];
    }
}

// Protected view constructor
Tensor::Tensor(std::shared_ptr<Storage> storage, std::vector<int> shape,
               std::vector<int> strides, int offset)
    : storage_(std::move(storage)),
      shape_(std::move(shape)),
      strides_(std::move(strides)),
      offset_(offset) {}

// ── Copy semantics (view / shared storage) ──

Tensor::Tensor(const Tensor& other)
    : storage_(other.storage_),
      shape_(other.shape_),
      strides_(other.strides_),
      offset_(other.offset_),
      requiresGrad_(other.requiresGrad_) {
    // Note: grad_ is NOT copied (intentional — PyTorch behaviour)
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        storage_ = other.storage_;
        shape_ = other.shape_;
        strides_ = other.strides_;
        offset_ = other.offset_;
        requiresGrad_ = other.requiresGrad_;
    }
    return *this;
}

// ── Accessors ──

int Tensor::rank() const {
    return static_cast<int>(shape_.size());
}

int Tensor::size() const {
    return computeSize(shape_);
}

const std::vector<int>& Tensor::shape() const {
    return shape_;
}

const std::vector<int>& Tensor::strides() const {
    return strides_;
}

int Tensor::offset() const {
    return offset_;
}

// ── N-dim indexing ──
// Maps multi-dimensional indices to flat storage index using strides.
// index = offset + sum(indices[i] * strides[i])

float& Tensor::operator()(std::initializer_list<int> indices) {
    auto it = indices.begin();
    int flatIdx = offset_;
    for (int dim = 0; dim < rank(); ++dim) {
        flatIdx += (*it) * strides_[dim];
        ++it;
    }
    return storage_->data()[flatIdx];
}

float Tensor::operator()(std::initializer_list<int> indices) const {
    auto it = indices.begin();
    int flatIdx = offset_;
    for (int dim = 0; dim < rank(); ++dim) {
        flatIdx += (*it) * strides_[dim];
        ++it;
    }
    return storage_->data()[flatIdx];
}

// ── Flat 1D access ──

float& Tensor::flat(int i) {
    return storage_->data()[offset_ + i];
}

float Tensor::flat(int i) const {
    return storage_->data()[offset_ + i];
}

// ── Raw data access ──

float* Tensor::rawData() {
    return storage_->data() + offset_;
}

const float* Tensor::rawData() const {
    return storage_->data() + offset_;
}

// ── Reshaping and views ──

Tensor Tensor::reshape(std::vector<int> newShape) const {
    // reshape creates a new view with the same storage
    int newSize = computeSize(newShape);
    if (newSize != size()) {
        throw std::invalid_argument("reshape: total size must match");
    }
    // Only works on contiguous tensors (strides == default strides)
    auto defaultStrides = computeStrides(shape_);
    if (strides_ != defaultStrides) {
        throw std::runtime_error("reshape: tensor must be contiguous. Use clone() first.");
    }
    return Tensor(storage_, std::move(newShape), computeStrides(newShape), offset_);
}

Tensor Tensor::view(std::vector<int> newShape) const {
    // view is an alias for reshape in our implementation
    return reshape(std::move(newShape));
}

Tensor Tensor::clone() const {
    // Deep copy: allocates new Storage and copies all data
    int totalSize = size();
    Tensor result(shape_);
    const float* src = rawData();
    float* dst = result.rawData();
    for (int i = 0; i < totalSize; ++i) {
        dst[i] = src[i];
    }
    return result;
}

// ── Element-wise operators ──
// All delegate to CPUBackend::instance() (Strategy pattern)

Tensor Tensor::operator+(const Tensor& other) const {
    Tensor result(shape_);
    CPUBackend::instance().add(rawData(), other.rawData(), result.rawData(), size());
    return result;
}

Tensor Tensor::operator-(const Tensor& other) const {
    Tensor result(shape_);
    CPUBackend::instance().sub(rawData(), other.rawData(), result.rawData(), size());
    return result;
}

Tensor Tensor::operator*(const Tensor& other) const {
    Tensor result(shape_);
    CPUBackend::instance().mul(rawData(), other.rawData(), result.rawData(), size());
    return result;
}

Tensor Tensor::operator*(float scalar) const {
    Tensor result(shape_);
    CPUBackend::instance().scalarMul(rawData(), scalar, result.rawData(), size());
    return result;
}

Tensor& Tensor::operator+=(const Tensor& other) {
    CPUBackend::instance().add(rawData(), other.rawData(), rawData(), size());
    return *this;
}

Tensor& Tensor::operator-=(const Tensor& other) {
    CPUBackend::instance().sub(rawData(), other.rawData(), rawData(), size());
    return *this;
}

// ── Apply function ──

Tensor Tensor::apply(std::function<float(float)> func) const {
    Tensor result(shape_);
    CPUBackend::instance().applyFunc(rawData(), result.rawData(), size(), func);
    return result;
}

// ── Fill ──

void Tensor::fill(float value) {
    float* ptr = rawData();
    for (int i = 0; i < size(); ++i) {
        ptr[i] = value;
    }
}

// ── Free functions ──

Tensor matmul(const Tensor& A, const Tensor& B) {
    // A must be [M x K], B must be [K x N]
    if (A.rank() != 2 || B.rank() != 2) {
        throw std::invalid_argument("matmul: both tensors must be 2D");
    }
    int M = A.shape()[0];
    int K = A.shape()[1];
    int K2 = B.shape()[0];
    int N = B.shape()[1];
    if (K != K2) {
        throw std::invalid_argument("matmul: inner dimensions must match");
    }
    Tensor C({M, N});
    CPUBackend::instance().matmul(A.rawData(), B.rawData(), C.rawData(), M, K, N);
    return C;
}

Tensor operator*(float scalar, const Tensor& t) {
    return t * scalar;
}

} // namespace nn
