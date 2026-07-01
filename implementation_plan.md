# Fused Autograd via Expression Templates

## Goal
The user proposed a brilliant optimization: instead of eagerly decomposing `T = X + Y + Z` into multiple intermediate `GradFn` nodes (`AddBackward`) and multiple intermediate `Tensor` allocations, we can leverage the **Expression Template Engine** to generate a single **FusedBackward** node. This node will compute `dT/dX`, `dT/dY`, and `dT/dZ` simultaneously in a single pass, completely eliminating graph allocation and intermediate tensor overhead for element-wise operations.

## Architecture & Feasibility

Currently, our Expression Templates (`AddExpr`, `MulExpr`) only evaluate the **forward pass** in a single fused NEON loop:
`dst[i] = expr.eval_neon(i);`

We can extend this exact concept to the **backward pass** by adding a `propagate_grad` and `propagate_grad_neon` method to every expression node.

### How it will work:
For `T = X * Y + Z`, the template tree is `AddExpr<MulExpr<Tensor, Tensor>, Tensor>`.
When `backward()` is called, we run **one single loop**:
```cpp
for (int i = 0; i < size; i+=4) {
    float32x4_t go = gradOutput.eval_neon(i);
    expr.propagate_grad_neon(i, go);
}
```

1. **`AddExpr::propagate_grad_neon(i, grad)`**:
   - Simply passes the gradient down to both children:
   - `lhs_.propagate_grad_neon(i, grad);`
   - `rhs_.propagate_grad_neon(i, grad);`
2. **`MulExpr::propagate_grad_neon(i, grad)`**:
   - Applies the chain rule natively in NEON registers!
   - `lhs_.propagate_grad_neon(i, vmulq_f32(grad, rhs_.eval_neon(i)));`
   - `rhs_.propagate_grad_neon(i, vmulq_f32(grad, lhs_.eval_neon(i)));`
3. **`Tensor::propagate_grad_neon(i, grad)` (The Leaf)**:
   - Accumulates the gradient directly into its own memory:
   - `existing = vld1q_f32(&grad_[i]);`
   - `vst1q_f32(&grad_[i], vaddq_f32(existing, grad));`

### Benefits:
- **Zero Intermediate Allocations**: Memory is only touched at the leaf tensors. No intermediate `gradOutput` tensors are created.
- **Single Graph Node**: The entire equation `X * Y + Z` becomes a single `ExprBackward` node in the topological sort.
- **Maximized SIMD Pipeline**: NEON registers will hold the chain rule derivatives, keeping the CPU pipeline completely full and avoiding memory bandwidth bottlenecks.

## Proposed Changes

### [MODIFY] `include/nn/Tensor/Expression.hpp`
- Add `propagate_grad(size_t i, float grad) const` to `TensorBase`, `AddExpr`, `SubExpr`, `MulExpr`, `DivExpr`.
- Add `propagate_grad_neon(size_t i, float32x4_t grad) const` inside `#ifdef __ARM_NEON`.
- Implement chain rule logic inside the `propagate_grad` methods for each arithmetic operator.

### [MODIFY] `include/nn/Tensor/Tensor.hpp`
- Add `propagate_grad` and `propagate_grad_neon` to `Tensor` (since it inherits from `TensorBase`). This method will use a `const_cast` or `mutable` on `grad_` to accumulate the incoming gradient directly into the tensor's storage.

### [NEW] `include/nn/Autograd/ExprBackward.hpp`
- A single, templated `GradFn` class: `template <TensorExpression Expr> class ExprBackward : public GradFn`.
- In its `backward(gradOutput)` method, it will run the single `ThreadPool::parallelFor` loop, calling `expr_.propagate_grad_neon(i, gradOutput_neon)`.

### [MODIFY] `src/Tensor/Tensor.cpp` (Eager Operators)
- We will change the non-template eager operators (`operator+`, etc.) to instead evaluate using the Expression Engine and attach `ExprBackward<AddExpr<Tensor, Tensor>>`.
- **Note:** For chained expressions like `(A + B) + C` to become a *single* `ExprBackward`, we will need the user to use the template operators (e.g., bypassing the eager interception) OR we can leave the eager operators as they are, but they will use `ExprBackward` internally for single operations, which is still faster than `Backend::add` because it fuses the backward pass!

## User Review Required

> [!WARNING]
> **Eager vs. Lazy Chaining**
> If you write `Tensor T = A + B + C;`, C++ will still eagerly evaluate `A + B` into a temporary `Tensor`, then add `C`. You will get two `ExprBackward` nodes. 
> To get a **single** fused node for `A + B + C` (getting all 3 grads at once), you must use lazy chaining (e.g., `Tensor T = A.expr() + B.expr() + C.expr();`), which builds the full tree before evaluation. 
> 
> Are you okay with this distinction? If so, this architecture will give us XLA/Torch.compile level performance purely through C++ templates!

## Verification Plan
1. **Compilation**: Verify the template metaprogramming compiles cleanly.
2. **Gradient Checks**: Create a test in `main.cpp`: `T = A.expr() * B.expr() + C.expr()`. Call `T.backward()` and assert that `A.grad`, `B.grad`, and `C.grad` match the expected mathematical values.
