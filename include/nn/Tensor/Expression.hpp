#pragma once

#include <vector>
#include <concepts>
#include <type_traits>

// ARM NEON SIMD: each expression node evaluates 4 floats at a time.
// The entire expression tree composes NEON intrinsics — no intermediate
// Tensor allocations AND no scalar-only evaluation bottleneck.
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace nn {

// CRTP Base class for all Tensors and Expressions
template <typename Derived>
class TensorBase {
   public:
    const Derived& derived() const { return static_cast<const Derived&>(*this); }
};

// Concept to restrict operations to our Tensor expression tree
template <typename T>
concept TensorExpression = std::derived_from<T, TensorBase<T>>;

// ── AddExpr ──
template <TensorExpression LHS, TensorExpression RHS>
class AddExpr : public TensorBase<AddExpr<LHS, RHS>> {
   public:
    AddExpr(const LHS& lhs, const RHS& rhs) : lhs_(lhs), rhs_(rhs) {}

    const std::vector<int>& shape() const { return lhs_.shape(); }

    float operator[](size_t i) const { return lhs_[i] + rhs_[i]; }

#ifdef __ARM_NEON
    // NEON: compose vaddq_f32 through the expression tree
    float32x4_t eval_neon(size_t i) const {
        return vaddq_f32(lhs_.eval_neon(i), rhs_.eval_neon(i));
    }
#endif

   private:
    const LHS& lhs_;
    const RHS& rhs_;
};

template <TensorExpression LHS, TensorExpression RHS>
AddExpr<LHS, RHS> operator+(const LHS& lhs, const RHS& rhs) {
    return AddExpr<LHS, RHS>(lhs, rhs);
}

// ── SubExpr ──
template <TensorExpression LHS, TensorExpression RHS>
class SubExpr : public TensorBase<SubExpr<LHS, RHS>> {
   public:
    SubExpr(const LHS& lhs, const RHS& rhs) : lhs_(lhs), rhs_(rhs) {}

    const std::vector<int>& shape() const { return lhs_.shape(); }

    float operator[](size_t i) const { return lhs_[i] - rhs_[i]; }

#ifdef __ARM_NEON
    float32x4_t eval_neon(size_t i) const {
        return vsubq_f32(lhs_.eval_neon(i), rhs_.eval_neon(i));
    }
#endif

   private:
    const LHS& lhs_;
    const RHS& rhs_;
};

template <TensorExpression LHS, TensorExpression RHS>
SubExpr<LHS, RHS> operator-(const LHS& lhs, const RHS& rhs) {
    return SubExpr<LHS, RHS>(lhs, rhs);
}

// ── MulExpr (element-wise Hadamard product) ──
template <TensorExpression LHS, TensorExpression RHS>
class MulExpr : public TensorBase<MulExpr<LHS, RHS>> {
   public:
    MulExpr(const LHS& lhs, const RHS& rhs) : lhs_(lhs), rhs_(rhs) {}

    const std::vector<int>& shape() const { return lhs_.shape(); }

    float operator[](size_t i) const { return lhs_[i] * rhs_[i]; }

#ifdef __ARM_NEON
    float32x4_t eval_neon(size_t i) const {
        return vmulq_f32(lhs_.eval_neon(i), rhs_.eval_neon(i));
    }
#endif

   private:
    const LHS& lhs_;
    const RHS& rhs_;
};

template <TensorExpression LHS, TensorExpression RHS>
MulExpr<LHS, RHS> operator*(const LHS& lhs, const RHS& rhs) {
    return MulExpr<LHS, RHS>(lhs, rhs);
}

// ── DivExpr ──
template <TensorExpression LHS, TensorExpression RHS>
class DivExpr : public TensorBase<DivExpr<LHS, RHS>> {
   public:
    DivExpr(const LHS& lhs, const RHS& rhs) : lhs_(lhs), rhs_(rhs) {}

    const std::vector<int>& shape() const { return lhs_.shape(); }

    float operator[](size_t i) const { return lhs_[i] / rhs_[i]; }

#ifdef __ARM_NEON
    float32x4_t eval_neon(size_t i) const {
#if defined(__aarch64__)
        // AArch64 has native vdivq_f32
        return vdivq_f32(lhs_.eval_neon(i), rhs_.eval_neon(i));
#else
        // ARMv7: reciprocal approximation + Newton-Raphson refinement
        float32x4_t b = rhs_.eval_neon(i);
        float32x4_t rec = vrecpeq_f32(b);
        rec = vmulq_f32(vrecpsq_f32(b, rec), rec);
        return vmulq_f32(lhs_.eval_neon(i), rec);
#endif
    }
#endif

   private:
    const LHS& lhs_;
    const RHS& rhs_;
};

template <TensorExpression LHS, TensorExpression RHS>
DivExpr<LHS, RHS> operator/(const LHS& lhs, const RHS& rhs) {
    return DivExpr<LHS, RHS>(lhs, rhs);
}

// ── ScalarMulExpr ──
template <TensorExpression LHS>
class ScalarMulExpr : public TensorBase<ScalarMulExpr<LHS>> {
   public:
    ScalarMulExpr(const LHS& lhs, float scalar) : lhs_(lhs), scalar_(scalar) {}

    const std::vector<int>& shape() const { return lhs_.shape(); }

    float operator[](size_t i) const { return lhs_[i] * scalar_; }

#ifdef __ARM_NEON
    float32x4_t eval_neon(size_t i) const {
        // Broadcast scalar to all 4 NEON lanes, multiply with LHS
        return vmulq_f32(lhs_.eval_neon(i), vdupq_n_f32(scalar_));
    }
#endif

   private:
    const LHS& lhs_;
    float scalar_;
};

template <TensorExpression LHS>
ScalarMulExpr<LHS> operator*(const LHS& lhs, float scalar) {
    return ScalarMulExpr<LHS>(lhs, scalar);
}

template <TensorExpression RHS>
ScalarMulExpr<RHS> operator*(float scalar, const RHS& rhs) {
    return ScalarMulExpr<RHS>(rhs, scalar);
}

// ── ScalarAddExpr ──
template <TensorExpression LHS>
class ScalarAddExpr : public TensorBase<ScalarAddExpr<LHS>> {
   public:
    ScalarAddExpr(const LHS& lhs, float scalar) : lhs_(lhs), scalar_(scalar) {}

    const std::vector<int>& shape() const { return lhs_.shape(); }

    float operator[](size_t i) const { return lhs_[i] + scalar_; }

#ifdef __ARM_NEON
    float32x4_t eval_neon(size_t i) const {
        return vaddq_f32(lhs_.eval_neon(i), vdupq_n_f32(scalar_));
    }
#endif

   private:
    const LHS& lhs_;
    float scalar_;
};

template <TensorExpression LHS>
ScalarAddExpr<LHS> operator+(const LHS& lhs, float scalar) {
    return ScalarAddExpr<LHS>(lhs, scalar);
}

template <TensorExpression RHS>
ScalarAddExpr<RHS> operator+(float scalar, const RHS& rhs) {
    return ScalarAddExpr<RHS>(rhs, scalar);
}

}  // namespace nn
