# Fused Autograd via Expression Templates — Full Evaluation & Plan

## Executive Summary

After reviewing every file in the autograd and tensor system, I identified **5 areas of change**, ordered by priority. Area 1 is a **critical correctness bug** that must be fixed before any optimization work. Areas 2–5 implement your fused backward proposal.

---

## Area 1: Critical Bug — `AutogradMeta` Shared Identity (MUST FIX FIRST)

> [!CAUTION]
> **`Tensor::backward()` is currently silently broken for leaf tensors.**
> The gradients computed during backward never reach the original weight tensors. This must be fixed before any autograd optimization.

### The Problem

When `AddBackward` stores its inputs:
```cpp
AddBackward::AddBackward(const Tensor& lhs, const Tensor& rhs) : lhs_(lhs), rhs_(rhs) {}
```
It copies `lhs` into `lhs_`. Because `grad_` is a `std::shared_ptr<Tensor>` that starts as `nullptr` on leaf tensors (weights), the copy gets its own `nullptr`. When `backward()` later calls:
```cpp
input.setGrad(std::make_shared<Tensor>(input_grads[i]));  // line 313
```
It sets `grad_` on the **copy inside GradFn**, not on the original weight tensor. The optimizer, which holds a raw pointer to the original weight tensor, sees `grad_ = nullptr` forever.

### The Fix: `AutogradMeta` struct

Extract `requiresGrad_`, `grad_`, and `gradFn_` into a shared struct:

```cpp
struct AutogradMeta {
    bool requiresGrad{false};
    std::shared_ptr<Tensor> grad;
    std::shared_ptr<GradFn> gradFn;
};
```

Store it as `std::shared_ptr<AutogradMeta> meta_` inside `Tensor`. Now when a `Tensor` is copied (into a `GradFn` node or anywhere), all copies share the **same** `AutogradMeta`. Setting `grad` on any copy updates all of them.

This is exactly how PyTorch's `TensorImpl` works — autograd metadata is shared across all aliases of a tensor.

### Performance Impact
- **Cost**: One extra `shared_ptr` indirection per autograd access (~1 cache miss, ~5ns).
- **Benefit**: Correctness. Without this, `backward()` produces no usable gradients.
- **Verdict**: **Mandatory**. No performance optimization matters if gradients are lost.

---

## Area 2: Performance Analysis of Current Eager Dispatch

### Current Flow for `T = A + B + C` (requiresGrad=true)

```
Step 1: tmp = A + B
  → Backend::add(A, B, tmp)       // NEON loop #1: read A, read B, write tmp
  → new AddBackward(A, B)         // heap alloc #1
  → tmp.gradFn_ = AddBackward

Step 2: T = tmp + C
  → Backend::add(tmp, C, T)       // NEON loop #2: read tmp, read C, write T
  → new AddBackward(tmp, C)       // heap alloc #2
  → T.gradFn_ = AddBackward
```

**Overhead per chained operation:**
| Cost Source | Per Operation | For `A + B + C` |
|---|---|---|
| NEON loop (read+write) | 1 pass over N floats | 2 passes |
| Temporary `Tensor` allocation | `Storage` + aligned alloc | 1 temporary (`tmp`) |
| `GradFn` heap allocation | `make_shared` (~40 bytes) | 2 nodes |
| `node_gradients` hash map lookup | O(1) amortized | 2 lookups during backward |

For a tensor of size 262144 (512×512):
- Each NEON pass: ~0.1ms (memory-bandwidth bound at ~40 GB/s on M1)
- Each `make_shared`: ~50ns
- **Total forward**: ~0.25ms (dominated by 2 memory passes)
- **Total backward**: ~0.35ms (2 more passes for gradient propagation + hash map overhead)

### Ideal Fused Flow for `T = A + B + C`

```
Step 1: expr = AddExpr<AddExpr<Tensor, Tensor>, Tensor>  // zero-cost, compile-time
Step 2: T = expr  // NEON loop: read A, read B, read C, write T — ONE pass
  → new ExprBackward<AddExpr<AddExpr<Tensor,Tensor>,Tensor>>(expr)  // heap alloc #1
```

| Cost Source | Fused |
|---|---|
| NEON loop | **1 pass** (vs 2) |
| Temporary allocation | **0** (vs 1) |
| `GradFn` nodes | **1** (vs 2) |
| Backward passes | **1 fused pass** (vs 2 separate) |

**Expected speedup for element-wise chains**: **~1.8–2×** for 3-operand chains, scaling linearly with chain length. For `A + B + C + D + E`, the current system does 4 passes; fused does 1 → **~4× speedup**.

---

## Area 3: Fused Forward + Backward via `propagate_grad`

### Design

Add two methods to every expression node:

```cpp
// Scalar fallback
void propagate_grad(size_t i, float grad) const;

// NEON: propagate 4 gradients simultaneously
void propagate_grad_neon(size_t i, float32x4_t grad) const;
```

### Chain Rule Implementation per Node

#### `AddExpr::propagate_grad`
```
d(a+b)/da = 1,  d(a+b)/db = 1
→ lhs_.propagate_grad(i, grad);
→ rhs_.propagate_grad(i, grad);
```
No arithmetic — just fan-out. Zero NEON instructions added.

#### `SubExpr::propagate_grad`
```
d(a-b)/da = 1,  d(a-b)/db = -1
→ lhs_.propagate_grad(i, grad);
→ rhs_.propagate_grad(i, vnegq_f32(grad));
```
One NEON negate instruction.

#### `MulExpr::propagate_grad`
```
d(a*b)/da = b,  d(a*b)/db = a
→ lhs_.propagate_grad(i, vmulq_f32(grad, rhs_.eval_neon(i)));
→ rhs_.propagate_grad(i, vmulq_f32(grad, lhs_.eval_neon(i)));
```
Two NEON multiplies. Note: `eval_neon` re-reads operand data, which is already in L1 cache from the forward pass.

#### `DivExpr::propagate_grad`
```
d(a/b)/da = 1/b,  d(a/b)/db = -a/b²
→ lhs_.propagate_grad(i, vdivq_f32(grad, rhs_.eval_neon(i)));
→ rhs_.propagate_grad(i, vnegq_f32(vdivq_f32(vmulq_f32(grad, lhs_.eval_neon(i)),
                                               vmulq_f32(rhs_.eval_neon(i), rhs_.eval_neon(i)))));
```

#### `ScalarMulExpr::propagate_grad`
```
d(a*s)/da = s
→ lhs_.propagate_grad(i, vmulq_f32(grad, vdupq_n_f32(scalar_)));
```

#### `ScalarAddExpr::propagate_grad`
```
d(a+s)/da = 1
→ lhs_.propagate_grad(i, grad);
```

#### `Tensor::propagate_grad` (Leaf Node — The Sink)
```cpp
void propagate_grad_neon(size_t i, float32x4_t grad) const {
    float* g = meta_->grad->rawData();  // uses AutogradMeta
    float32x4_t existing = vld1q_f32(&g[i]);
    vst1q_f32(&g[i], vaddq_f32(existing, grad));
}
```
This is the only node that touches memory. All intermediate nodes operate purely in NEON registers.

### Performance: Fused Backward for `T = A * B + C`

**Current (3 separate operations):**
```
AddBackward::backward(gradOutput):
    return {gradOutput, gradOutput};           // 1 copy (or 2 shared views)
MulBackward::backward(gradOutput):
    return {gradOutput * B, gradOutput * A};   // 2 NEON passes + 2 temporary tensor allocations.
```
Total: ~3 NEON passes + 2 temporary tensor allocations.

**Fused:**
```
propagate_grad_neon(i, go):
  AddExpr: fan-out go to both children
    MulExpr: lhs_.propagate_grad(i, vmulq_f32(go, B[i]))  → writes to A.grad
             rhs_.propagate_grad(i, vmulq_f32(go, A[i]))  → writes to B.grad
    Tensor(C): writes go to C.grad
```
Total: **1 NEON pass**, **0 temporary allocations**. All gradient writes go directly to leaf `.grad` storage.

---

## Area 4: `ExprBackward` — Templated GradFn Bridge

> [!IMPORTANT]
> Expression templates are compile-time constructs. `GradFn` is a runtime virtual hierarchy. `ExprBackward` bridges the two worlds by type-erasing the expression tree into a `GradFn` node.

```cpp
template <TensorExpression Expr>
class ExprBackward : public GradFn {
public:
    ExprBackward(const Expr& expr, std::vector<Tensor*> leaves)
        : expr_(/* stored copy */), leaves_(std::move(leaves)) {}

    std::string name() const override { return "ExprBackward"; }

    std::vector<Tensor> backward(const Tensor& gradOutput) override {
        // Zero all leaf grads first
        for (Tensor* leaf : leaves_) {
            if (!leaf->grad()) leaf->setGrad(std::make_shared<Tensor>(leaf->shape()));
            leaf->grad()->fill(0.0f);
        }

        // Single fused pass
        float* go = gradOutput.rawData();
        int n = gradOutput.size();
        for (int i = 0; i + 3 < n; i += 4) {
            float32x4_t g = vld1q_f32(&go[i]);
            expr_.propagate_grad_neon(i, g);
        }
        // scalar tail...

        // Collect results
        std::vector<Tensor> results;
        for (Tensor* leaf : leaves_) {
            results.push_back(*leaf->grad());
        }
        return results;
    }

    std::vector<Tensor> inputs() const override {
        std::vector<Tensor> result;
        for (Tensor* leaf : leaves_) result.push_back(*leaf);
        return result;
    }

private:
    Expr expr_;                    // The expression tree (stored by value — refs dangle)
    std::vector<Tensor*> leaves_;  // Pointers to leaf tensors
};
```

> [!WARNING]
> **Lifetime issue**: Expression nodes store `const LHS&` and `const RHS&`. If we store the expression inside `ExprBackward`, the references will dangle after the statement ends. We need to either:
> 1. Change expression nodes to store by value (increases expression object size but safe), OR
> 2. Store the expression by value AND the leaf tensors by shared_ptr in `ExprBackward`, reconstructing references.
> 
> **Recommendation**: Option 1 (store by value). The expression nodes are tiny (2 pointers each → 2 values each = a few hundred bytes for deep trees). This is negligible compared to the tensor data.

---

## Area 5: Scope & Limitations

### What CAN be fused (element-wise ops)
- `+`, `-`, `*`, `/`, scalar multiply, scalar add
- Any chain of these: `A * B + C - D * 2.0f`
- Backward pass for all of the above

### What CANNOT be fused
- **`matmul`**: Not element-wise. Uses tiled NEON with completely different memory access patterns. Must remain as eager `MatMulBackward`.
- **Activations** (`relu`, `sigmoid`, `tanh`, `softmax`): These go through `Backend` methods with specialized NEON implementations (e.g., `vcgtq_f32` mask for ReLU backward). They must remain as eager `ActivationOps`.
- **Loss functions**: Reductions (sum, mean) break the element-wise model.

### The Eager/Lazy Boundary

| User writes | Dispatch path | Graph nodes |
|---|---|---|
| `Tensor T = A + B;` | Eager (both are `Tensor`) | 1 `AddBackward` |
| `Tensor T = A + B + C;` | Eager (A+B → tmp, tmp+C → T) | 2 `AddBackward` |
| `auto expr = A.lazy() + B.lazy() + C.lazy(); Tensor T = expr;` | Fused template | 1 `ExprBackward` |
| `Tensor T = matmul(A, B) + C;` | matmul=eager, +C=eager | 1 `MatMulBackward` + 1 `AddBackward` |

To get the full benefit of fusion, the user must explicitly opt into lazy mode with `.lazy()` (or `.expr()`). This is analogous to PyTorch's `torch.compile()` — explicit opt-in for fusion.

---

## Proposed Changes (File-by-File)

### Phase A: Fix AutogradMeta (Correctness)

#### [NEW] `include/nn/Autograd/AutogradMeta.hpp`
- Define `struct AutogradMeta { bool requiresGrad; shared_ptr<Tensor> grad; shared_ptr<GradFn> gradFn; }`.

#### [MODIFY] [Tensor.hpp](file:///Users/huynguyen/Documents/CS200-Cpp/include/nn/Tensor/Tensor.hpp)
- Replace `requiresGrad_`, `grad_`, `gradFn_` with `std::shared_ptr<AutogradMeta> meta_`.
- Update all accessors (`requiresGrad()`, `grad()`, `gradFn()`, setters).
- Add `void initMeta()` helper to lazily create meta on first autograd use.

#### [MODIFY] [Tensor.cpp](file:///Users/huynguyen/Documents/CS200-Cpp/src/Tensor/Tensor.cpp)
- Copy constructor: share `meta_` pointer (not deep copy).
- `backward()`: Remove `node_gradients` hash map. Use `meta_->grad` directly since all copies now share the same meta.
- Eager operators: unchanged interface, but internally use `meta_`.

---

### Phase B: Fused Expression Backward (Performance)

#### [MODIFY] [Expression.hpp](file:///Users/huynguyen/Documents/CS200-Cpp/include/nn/Tensor/Expression.hpp)
- Add `propagate_grad(size_t i, float grad)` and `propagate_grad_neon(size_t i, float32x4_t grad)` to:
  - `AddExpr`, `SubExpr`, `MulExpr`, `DivExpr`, `ScalarMulExpr`, `ScalarAddExpr`
- Change expression nodes to store operands **by value** (not by reference) for safe lifetime in `ExprBackward`.
  - Add a parallel set of "owning" expression types (e.g., `OwnedAddExpr`) or a template parameter controlling ownership.

#### [MODIFY] [Tensor.hpp](file:///Users/huynguyen/Documents/CS200-Cpp/include/nn/Tensor/Tensor.hpp)
- Add `propagate_grad(size_t i, float grad)` and `propagate_grad_neon(size_t i, float32x4_t grad)` to `Tensor`.
- Add `Tensor lazy() const` — returns a lightweight wrapper that forces template operator dispatch.

#### [NEW] `include/nn/Autograd/ExprBackward.hpp`
- Template class `ExprBackward<Expr> : public GradFn`.
- Single fused backward loop with `propagate_grad_neon`.

#### [MODIFY] [Tensor.cpp](file:///Users/huynguyen/Documents/CS200-Cpp/src/Tensor/Tensor.cpp)
- `Tensor(const Expr& expr)` constructor: if any leaf in the expression tree has `requiresGrad`, attach `ExprBackward<Expr>`.

---

## Verification Plan

### Phase A Verification
1. **Unit test**: Create two tensors `W` (requiresGrad=true) and `X`. Compute `Y = W + X`. Call `Y.backward()`. Assert `W.grad()` is not nullptr and contains `[1, 1, 1, ...]`.
2. **Identity test**: Copy `W` into `GradFn` node, set grad on the copy, verify original `W.grad()` reflects the change.

### Phase B Verification
1. **Gradient correctness**: For `T = A.lazy() * B.lazy() + C.lazy()`, compare `A.grad`, `B.grad`, `C.grad` against numerical gradient check (ε=1e-4).
2. **Performance benchmark**: Time `A + B + C + D + E` for size=1M, comparing eager (5 passes) vs fused (1 pass). Expect ~4–5× speedup.
3. **Build test**: `cmake .. && make -j8` clean compilation.
