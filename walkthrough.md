# Fused Autograd via Expression Templates — Implementation Walkthrough

We have successfully resolved the correctness issues in our autograd engine and implemented the **Fused Autograd via Expression Templates** optimization. All unit tests, including a new comprehensive test for fused expression backpropagation, pass successfully.

---

## 🛠️ Changes Implemented

### 1. Correctness: `AutogradMeta` Shared Identity
- **The Issue**: Copies of `Tensor` made inside `GradFn` classes did not share gradient accumulator memory when the initial `grad_` was `nullptr`.
- **The Fix**: Defined `struct AutogradMeta` in [AutogradMeta.hpp](file:///Users/huynguyen/Documents/CS200-Cpp/include/nn/Autograd/AutogradMeta.hpp) and replaced individual fields in `Tensor` with `std::shared_ptr<AutogradMeta> meta_`.
- **Outcome**: All tensor aliases, views, and copies now share a unified autograd identity, allowing gradients to correctly flow back to leaf parameter tensors.

### 2. Element-Wise SIMD Gradient Propagation
- **The Design**: Added `propagate_grad(size_t i, float grad)` and `propagate_grad_neon(size_t i, float32x4_t grad)` across all expression templates in [Expression.hpp](file:///Users/huynguyen/Documents/CS200-Cpp/include/nn/Tensor/Expression.hpp).
- **Behavior**:
  - `AddExpr` / `SubExpr`: Fans out gradient values down the tree.
  - `MulExpr` / `DivExpr`: Evaluates derivatives natively in NEON SIMD registers.
  - `Tensor`: Accumulates gradients into its own memory in-place.
- **Operand Ownership**: Changed expression types to store child nodes **by value** (instead of `const &`) to prevent lifetime issues (dangling references) when expression trees are stored inside the autograd graph.

### 3. Fused Autograd Bridge: `ExprBackward`
- **Bridge Design**: Created [ExprBackward.hpp](file:///Users/huynguyen/Documents/CS200-Cpp/include/nn/Autograd/ExprBackward.hpp) as a templated `GradFn` node wrapper.
- **Zero Allocations**: Pre-allocates and clears leaf gradients once, then runs a single parallelized SIMD loop to write gradients directly to leaf storages. No intermediate gradient tensors are ever allocated.
- **Double-Accumulation Fix**: Checked for `ExprBackward` in `Tensor::backward()` to bypass the default eager accumulation step (since `ExprBackward` directly writes to leaves during the propagation pass).

### 4. Opt-In Interface: `LazyTensor`
- **Interface**: Implemented `Tensor::lazy()`, which wraps a tensor inside `LazyTensor` to bypass eager operators and force template dispatch.
- **Usage Example**:
  ```cpp
  nn::Tensor T = A.lazy() * B.lazy() + C.lazy();
  T.backward(); // Triggers a single fused backward pass
  ```

---

## 🧪 Verification & Unit Tests

### Fused Autograd Test Case
Added a detailed verification suite in [test_nn.cpp](file:///Users/huynguyen/Documents/CS200-Cpp/tests/test_nn.cpp#L279):
1. **Mathematical Check**: Verified that the forward pass evaluates `T = A * B + C` correctly to `10.0f`.
2. **Derivative Check**: Verified that the backward pass computes the correct gradients:
   - $\frac{\partial T}{\partial A} = B = 3.0$
   - $\frac{\partial T}{\partial B} = A = 2.0$
   - $\frac{\partial T}{\partial C} = 1.0$
3. **Chained Addition Check**: Reset gradients and verified `T = A + B + C` yields $\frac{\partial T}{\partial A} = \frac{\partial T}{\partial B} = \frac{\partial T}{\partial C} = 1.0$.

### Run Results
All tests compile and pass:
```bash
$ ./test_runner
========================================================
                NN LIBRARY UNIT TESTS                   
========================================================
[ RUN      ] test_aligned_allocator
[       OK ] test_aligned_allocator
[ RUN      ] test_tensor_basics
[       OK ] test_tensor_basics
[ RUN      ] test_matrix_operations
[       OK ] test_matrix_operations
[ RUN      ] test_vector_operations
[       OK ] test_vector_operations
[ RUN      ] test_model_regression_linear
[       OK ] test_model_regression_linear
[ RUN      ] test_model_regression_quadratic
[       OK ] test_model_regression_quadratic
[ RUN      ] test_fused_autograd
[       OK ] test_fused_autograd
========================================================
              ALL TESTS PASSED SUCCESSFULLY!            
========================================================
```
