#pragma once

#include "nn/Tensor/Storage.hpp"
#include "nn/Tensor/Expression.hpp"
#include <functional>
#include <initializer_list>
#include <memory>
#include <vector>

namespace nn {

class Backend;  // Forward declaration
class GradFn;   // Forward declaration

class Tensor : public TensorBase<Tensor> {
   public:
    // ── Constructors ──
    // Create a zero-filled tensor with the given shape
    explicit Tensor(std::vector<int> shape);
    // Create a tensor from existing data with the given shape
    Tensor(std::vector<float> data, std::vector<int> shape);

    // Copy semantics: shares Storage (Flyweight / view semantics)
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);

    // Move semantics
    Tensor(Tensor&& other) noexcept = default;
    Tensor& operator=(Tensor&& other) noexcept = default;

    // Expression Template Integration
    template <TensorExpression Expr>
    Tensor(const Expr& expr);

    template <TensorExpression Expr>
    Tensor& operator=(const Expr& expr);

    virtual ~Tensor() = default;

    // ── Accessors ──
    int rank() const;
    int size() const;
    const std::vector<int>& shape() const;
    const std::vector<int>& strides() const;
    int offset() const;

    // ── N-dim indexing ──
    // Usage: tensor({i, j, k}) accesses element at [i][j][k]
    float& operator()(std::initializer_list<int> indices);
    float operator()(std::initializer_list<int> indices) const;

    // Flat 1D access (ignores shape, directly indexes storage + offset)
    float& flat(int i);
    float flat(int i) const;

    // For expression templates (scalar fallback for tail elements)
    float operator[](size_t i) const { return flat(i); }

#ifdef __ARM_NEON
    // NEON: load 4 contiguous floats from raw data at position i.
    // This is the leaf node in the expression tree — all expression
    // nodes ultimately call this to fetch source data.
    float32x4_t eval_neon(size_t i) const { return vld1q_f32(rawData() + i); }
#endif

    // ── Reshaping and views ──
    Tensor reshape(std::vector<int> newShape) const;
    Tensor view(std::vector<int> newShape) const;
    Tensor clone() const;

    // Contiguity checks (matches PyTorch semantics)
    bool isContiguous() const;
    Tensor contiguous() const;

    // ── Raw data access ──
    float* rawData();
    const float* rawData() const;

    // In-place operations (evaluate expressions)
    template <TensorExpression Expr>
    Tensor& operator+=(const Expr& expr);

    template <TensorExpression Expr>
    Tensor& operator-=(const Expr& expr);

    // Fill the tensor with a constant value
    void fill(float value);

    // ── Autograd ──
    bool requiresGrad() const { return requiresGrad_; }
    void setRequiresGrad(bool val) { requiresGrad_ = val; }
    
    std::shared_ptr<Tensor> grad() const { return grad_; }
    void setGrad(std::shared_ptr<Tensor> g) { grad_ = g; }

    std::shared_ptr<GradFn> gradFn() const { return gradFn_; }
    void setGradFn(std::shared_ptr<GradFn> fn) { gradFn_ = fn; }

    // Computes gradients traversing the computational graph backwards
    void backward(const Tensor& gradient = Tensor());

   protected:
    std::shared_ptr<Storage> storage_;
    std::vector<int> shape_;
    std::vector<int> strides_;
    int offset_{0};
    int size_{0};  // Cached — avoids recomputing via std::accumulate per operator call

    bool requiresGrad_{false};
    std::shared_ptr<Tensor> grad_;
    std::shared_ptr<GradFn> gradFn_;

    // Helper: compute strides from shape (row-major / C-contiguous)
    static std::vector<int> computeStrides(const std::vector<int>& shape);

    // Helper: compute total number of elements from shape
    static int computeSize(const std::vector<int>& shape);

    // Protected constructor for creating views (shared storage, custom offset/strides)
    Tensor(std::shared_ptr<Storage> storage, std::vector<int> shape, std::vector<int> strides, int offset);
};

// Free function: matrix multiplication  (dispatches to Backend)
Tensor matmul(const Tensor& A, const Tensor& B);

// ── Eager Operator Overloads (Autograd Dual-Dispatch) ──
// These non-template overloads take precedence over the Expression Template ones.
// When called, they will eagerly evaluate the operation and attach a GradFn if
// requiresGrad is true on either operand.
Tensor operator+(const Tensor& lhs, const Tensor& rhs);
Tensor operator-(const Tensor& lhs, const Tensor& rhs);
Tensor operator*(const Tensor& lhs, const Tensor& rhs);
Tensor operator/(const Tensor& lhs, const Tensor& rhs);

}  // namespace nn

// Implementation of template methods
#include "nn/Core/ThreadPool.hpp"

namespace nn {

template <TensorExpression Expr>
Tensor::Tensor(const Expr& expr) : Tensor(expr.shape()) {
    *this = expr;
}

template <TensorExpression Expr>
Tensor& Tensor::operator=(const Expr& expr) {
    // Lazy evaluation: the expression tree is evaluated here in a single
    // fused pass. With NEON, each iteration processes 4 floats — the
    // entire expression tree composes NEON intrinsics (no intermediates).
    float* dst = rawData();
    int totalSize = size();
    ThreadPool::instance().parallelFor(0, totalSize, [dst, &expr](int start, int end) {
        int i = start;
#ifdef __ARM_NEON
        for (; i + 3 < end; i += 4) {
            vst1q_f32(&dst[i], expr.eval_neon(i));
        }
#endif
        for (; i < end; ++i) {
            dst[i] = expr[i];
        }
    });
    return *this;
}

template <TensorExpression Expr>
Tensor& Tensor::operator+=(const Expr& expr) {
    float* dst = rawData();
    int totalSize = size();
    ThreadPool::instance().parallelFor(0, totalSize, [dst, &expr](int start, int end) {
        int i = start;
#ifdef __ARM_NEON
        for (; i + 3 < end; i += 4) {
            float32x4_t existing = vld1q_f32(&dst[i]);
            vst1q_f32(&dst[i], vaddq_f32(existing, expr.eval_neon(i)));
        }
#endif
        for (; i < end; ++i) {
            dst[i] += expr[i];
        }
    });
    return *this;
}

template <TensorExpression Expr>
Tensor& Tensor::operator-=(const Expr& expr) {
    float* dst = rawData();
    int totalSize = size();
    ThreadPool::instance().parallelFor(0, totalSize, [dst, &expr](int start, int end) {
        int i = start;
#ifdef __ARM_NEON
        for (; i + 3 < end; i += 4) {
            float32x4_t existing = vld1q_f32(&dst[i]);
            vst1q_f32(&dst[i], vsubq_f32(existing, expr.eval_neon(i)));
        }
#endif
        for (; i < end; ++i) {
            dst[i] -= expr[i];
        }
    });
    return *this;
}

}  // namespace nn
