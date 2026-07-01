# TASKS.md — CS200 C++ Deep Learning Library

> Phase-based task checklist. Update `[ ]` → `[x]` as tasks complete.

---

## Phase 1: Core Foundation
> **Goal**: Library compiles and trains a simple network, matching the C# demo output.

- [x] **1.1** Initialize git repo, create `CMakeLists.txt` (C++20, `add_executable`)
- [x] **1.2** Create `.gitignore` (build/, .DS_Store, *.o, *.dSYM)
- [x] **1.3** Implement `AlignedAllocator<T, 128>` in `include/nn/Core/AlignedAllocator.hpp`
- [x] **1.4** Implement `Storage` class (shared ref-counted storage with AlignedAllocator)
- [x] **1.5** Implement `Tensor` class — constructors, shape, strides, offset, indexing, clone, reshape, view
- [x] **1.6** Implement `Backend` abstract interface (pure virtual add/sub/mul/div/matmul/applyFunc)
- [x] **1.7** Implement `CPUBackend` — scalar (non-SIMD) implementations of all Backend methods
- [x] **1.8** Wire Tensor operators (+, -, *, /) to delegate through CPUBackend
- [x] **1.9** Implement `Matrix` subclass — rows, cols, transpose, identity, rowView, colView, determinant
- [x] **1.10** Implement `matmul()` free function (naive triple-loop, through Backend)
- [x] **1.11** Implement `Vector` subclass — dimension, dot product, scale, swap
- [x] **1.12** Implement `Layer` abstract base class (forward, backward, parameters, training flag)
- [x] **1.13** Implement `Linear` layer (weights, bias, Xavier init, forward, backward, parameters)
- [x] **1.14** Implement `Activation` layer with Factory Methods: ReLU, Sigmoid, Tanh
- [x] **1.15** Implement `Sequential` model (vector of unique_ptr<Layer>, forward, backward, parameters)
- [x] **1.16** Implement `Optimizer` abstract base, `SGD` optimizer (step + zeroGrad)
- [x] **1.17** Implement `DataSample` and `DataLoader` (load, shuffle, index access)
- [x] **1.18** Implement `main.cpp` — y=x² regression demo matching C# Program.cs
- [x] **1.19** Build and test: `mkdir build && cd build && cmake .. && make && ./nn_demo`
- [x] **1.20** Verify training converges — loss should decrease over 200 epochs
- [x] **1.21** Git commit: `feat: Phase 1 complete — core foundation`

---

## Phase 2: Bare-Metal Performance
> **Goal**: NEON SIMD, thread pool, tiled matmul. Measurable speedup over Phase 1.

- [x] **2.1** Add NEON SIMD to `CPUBackend::add()` — `float32x4_t` with 4-wide vectorization
- [x] **2.2** Add NEON SIMD to `CPUBackend::sub()`, `mul()`, `div()`, `scalarMul()`
- [x] **2.3** Add NEON SIMD to `CPUBackend::matmul()` — inner loop with `vfmaq_f32` (fused multiply-add)
- [x] **2.4** Implement tiled matmul in CPUBackend (32×32 block size for L1 cache)
- [x] **2.5** Implement `ThreadPool` singleton (std::thread workers, mutex+condvar task queue)
- [x] **2.6** Add `ThreadPool::parallelFor()` — splits range across workers
- [x] **2.7** Integrate parallelFor into CPUBackend for ops with n > 4096
- [x] **2.8** Implement expression templates: `AddExpr<LHS, RHS>`, `MulExpr`, `ScalarMulExpr`
- [x] **2.9** Wire Tensor operators to return expression templates, evaluate on assignment
- [x] **2.10** Add benchmark harness in `main.cpp` — compare Phase 1 vs Phase 2 training time
- [x] **2.11** Git commit: `perf: Phase 2 complete — NEON SIMD + threading`

---

## Phase 3: Design Patterns & Features
> **Goal**: Showcase all 13 design patterns. Add autograd, loss functions, advanced layers.

- [x] **3.1** Implement `GradFn` abstract base class (backward, inputs, name)
- [x] **3.2** Implement `AddBackward`, `SubBackward`, `MulBackward` GradFn nodes
- [x] Phase 1: Bare-Metal Matrix Math & Base Structure (CPU)
- [x] Phase 2: Core Computations (SIMD, ThreadPool, Expression Templates)
- [x] Phase 3: Autograd Scaffolding & Computational Graph
  - [x] `GradFn` base and concrete subclasses (e.g., `AddBackward`, `MatMulBackward`).
  - [x] `Tensor` backward hooks and reverse topological sort (`Tensor::backward()`).
  - [x] Integrate Eager Dual-Dispatch for operations when `requiresGrad == true`.
- [x] **3.7** Implement `Tensor::backward()` — topological sort + reverse traversal
- [ ] **3.8** Implement `Loss` abstract base class (compute, gradient)
- [ ] **3.9** Implement `MSELoss` (mean squared error with gradient)
- [ ] **3.10** Implement `CrossEntropyLoss` (with softmax + log-likelihood)
- [ ] **3.11** Implement `Dropout` layer (random mask during training, pass-through during eval)
- [ ] **3.12** Implement `BatchNorm` layer (running mean/var, gamma/beta)
- [ ] **3.13** Implement `Adam` optimizer (moment estimates, bias correction)
- [ ] **3.14** Implement `SequentialBuilder` (fluent API: `.add<Linear>(1,32).add(Activation::ReLU()).build()`)
- [ ] **3.15** Implement `TrainingCallback` interface + `PrintLogger` + `EarlyStopping`
- [ ] **3.16** Implement `Checkpoint` (save/load model weights to binary file)
- [x] **3.17** Implement `Device` enum + factory (Device::cpu(), Device::metal())
- [ ] **3.18** Implement `DataLoader` iterator (`begin()`/`end()`, range-for over batches)
- [x] **3.19** Add `LeakyReLU(alpha)` and `Softmax` activation functions
- [ ] **3.20** Update `main.cpp` — demo all patterns with comments identifying each one
- [ ] **3.21** Verify autograd gradients with numerical gradient check (ε=1e-4)
- [ ] **3.22** Git commit: `feat: Phase 3 complete — 13 design patterns + autograd`

---

## Phase 4: Metal GPU Acceleration
> **Goal**: GPU-accelerated matrix multiplication on Apple M1. CPU vs GPU benchmark.

- [x] **4.1** Create `MetalBackend.hpp` with PIMPL pattern (hide Objective-C++ behind `struct Impl`)
- [x] **4.2** Create `MetalBackend.mm` — Objective-C++ bridge to Metal API
- [x] **4.3** Initialize Metal device, command queue, compile pipeline state
- [x] **4.4** Write `matmul.metal` compute shader (threadgroup tiling for shared memory)
- [x] **4.5** Implement `MetalBackend::matmul()` — allocate buffers, dispatch compute, read results
- [x] **4.6** Leverage M1 unified memory — use `MTLResourceStorageModeShared` for zero-copy
- [x] **4.7** Add elementwise shaders (add, mul, apply) to `ops.metal`
- [x] **4.8** Wire `Device::metal()` to create MetalBackend
- [x] **4.9** Update CMakeLists.txt — compile `.mm` files, link Metal.framework
- [x] **4.10** Add CPU vs GPU benchmark in `main.cpp` (sweep matrix sizes 64–2048)
- [x] **4.11** Git commit: `feat: Phase 4 complete — Metal GPU acceleration`
