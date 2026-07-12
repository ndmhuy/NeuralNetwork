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
- [x] **3.8** Implement `Loss` abstract base class (compute, gradient)
- [x] **3.9** Implement `MSELoss` (mean squared error with gradient)
- [x] **3.10** Implement `CrossEntropyLoss` (with softmax + log-likelihood)
- [x] **3.11** Implement `Dropout` layer (random mask during training, pass-through during eval)
- [x] **3.12** Implement `BatchNorm` layer (running mean/var, gamma/beta)
- [x] **3.13** Implement `Adam` optimizer (moment estimates, bias correction)
- [x] **3.14** Implement `SequentialBuilder` (fluent API: `.add<Linear>(1,32).add(Activation::ReLU()).build()`)
- [x] **3.15** Implement `TrainingCallback` interface + `PrintLogger` + `EarlyStopping`
- [x] **3.16** Implement `Checkpoint` (save/load model weights to binary file)
- [x] **3.17** Implement `Device` enum + factory (Device::cpu(), Device::metal())
- [x] **3.18** Implement `DataLoader` iterator (`begin()`/`end()`, range-for over batches)
- [x] **3.19** Add `LeakyReLU(alpha)` and `Softmax` activation functions
- [x] **3.20** Update `main.cpp` — demo all patterns with comments identifying each one
- [x] **3.21** Verify autograd gradients with numerical gradient check (ε=1e-4)
- [x] **3.22** Git commit: `feat: Phase 3 complete — 13 design patterns + autograd`

---

## Phase 3.5: Hybrid Module-Autograd Integration
> **Goal**: Unify manual backward (inside Modules) with tensor autograd (between Modules).
> Entire Sequential containers act as single "big nodes" in the autograd graph, keeping
> hand-optimized backward math internally. Autograd handles gradient routing between modules
> for non-sequential architectures (ResNet, Transformer, GAN, etc.).

- [x] **3.5.1** Enable `requiresGrad(true)` on `Linear` weights and bias tensors at construction
- [x] **3.5.2** Refactor `Layer::parameters()` to return `std::vector<Tensor*>` (drop the separate grad pointer)
- [x] **3.5.3** Implement `ModuleBackward` GradFn: wraps a Module's manual `backward()` chain as one autograd node
  - Stores saved input + references to all parameter tensors
  - `backward(gradOutput)` calls the module's existing backward chain internally
  - Accumulates parameter gradients into `AutogradMeta::grad` (not layer-private fields)
- [x] **3.5.4** Modify `Sequential::forward()` to attach `ModuleBackward` to its output tensor
  - Note: We chose the even cleaner "each layer module acts as a node" approach, meaning Sequential is just a container and each layer registers its own node.
- [x] **3.5.5** Refactor `Optimizer` to read gradients from `param->grad()` (AutogradMeta) instead of separate grad tensor
  - Update `SGD::step()` and `zeroGrad()` to use unified gradient storage
- [x] **3.5.6** Implement `MSELoss` as autograd-aware: returns scalar tensor with `MSEBackward` GradFn attached
- [x] **3.5.7** Implement `CrossEntropyLoss` as autograd-aware GradFn node
- [x] **3.5.8** Update training loop in `main.cpp` to use `loss.backward()` instead of manual `model.backward(grad)`
- [x] **3.5.9** Remove layer-private `weightGrad_`, `biasGrad_`, `lastInput_` from `Linear` (cleanup)
  - Grads live in `AutogradMeta`
- [x] **3.5.10** Verify hybrid system: numerical gradient check confirms identical results to old manual system (ε=1e-4)
- [x] **3.5.11** Demo: ResNet-style skip connection — `output = block(x) + x` — verify autograd routes gradients through both paths
- [x] **3.5.12** Git commit: `feat: Phase 3.5 complete — hybrid module-autograd integration`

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

---

## Phase 5: Convolutional Neural Networks (CNN)
> **Goal**: 2D Spatial convolutions, pooling, and image processing.
> Implements manual optimized backward passes inside leaf Conv modules, keeping
> the autograd graph sparse.

- [ ] **5.1** Implement `Conv2d` layer (leaf module, parameters: weights, bias, strides, padding, dilation)
- [ ] **5.2** Implement optimized 2D convolution forward pass (using im2col + gemm / CPUBackend::matmul)
- [ ] **5.3** Implement Conv2d backward pass (manual backward w.r.t input, weights, bias)
- [ ] **5.4** Implement `MaxPool2d` and `AvgPool2d` layers (forward and manual backward)
- [ ] **5.5** Implement `Flatten` layer (reshapes multi-dimensional tensors to 2D for linear layers)
- [ ] **5.6** Build a simple image classification model (Conv2d -> MaxPool -> Flatten -> Linear -> Softmax)
- [ ] **5.7** Verify convergence on MNIST dataset with hybrid autograd
- [ ] **5.8** Git commit: `feat: Phase 5 complete — CNN support`

---

## Phase 6: Recurrent Neural Networks (RNN & LSTM)
> **Goal**: Sequence modeling with hidden states.
> Leverages autograd to route gradients across temporal steps (Backpropagation Through Time)
> while cell updates are computed via manual backward nodes.

- [ ] **6.1** Implement `RNNCell` layer (leaf module: `h_t = tanh(x_t * W_ih + h_{t-1} * W_hh + b)`)
- [ ] **6.2** Implement `LSTMCell` layer (leaf module: gates f, i, g, o, cell state c_t, hidden state h_t)
- [ ] **6.3** Implement sequential unrolling helper / loop in custom composite module `RNN` / `LSTM`
- [ ] **6.4** Verify that autograd correctly unrolls the computational graph for Backpropagation Through Time (BPTT)
- [ ] **6.5** Implement a character-level sequence prediction demo in `main.cpp`
- [ ] **6.6** Git commit: `feat: Phase 6 complete — RNN & LSTM sequence modeling`

---

## Phase 7: Transformers & Attention Mechanics
> **Goal**: Scaled dot-product attention, multi-head projections, and normalization.
> Combines manual leaf projection backwords with dynamic autograd attention routing.

- [ ] **7.1** Implement `Embedding` layer (leaf module, maps token indices to dense vectors)
- [ ] **7.2** Implement `MultiHeadAttention` composite module (Linear projections, scaled dot-product attention, transpose, softmax, matmul)
- [ ] **7.3** Implement causal attention masking for decoder self-attention
- [ ] **7.4** Implement `LayerNorm` (Layer Normalization) layer with manual forward and backward
- [ ] **7.5** Assemble `TransformerEncoderLayer` and `TransformerDecoderLayer` (residual connections + feedforward networks)
- [ ] **7.6** Implement positional encoding (sinusoidal or learned embeddings)
- [ ] **7.7** Git commit: `feat: Phase 7 complete — Multi-head Attention & Transformers`

---

## Phase 8: Large Language Models (LLM) & Inference Optimizations
> **Goal**: Generative autoregressive transformer modeling.
> Uses KV-caches and NoGrad scopes to run fast interactive inference.

- [ ] **8.1** Implement key-value (KV) caching inside `MultiHeadAttention` for fast autoregressive decoding
- [ ] **8.2** Implement `NoGrad` scope-guarded inference loop for generating text token-by-token
- [ ] **8.3** Support loading pre-trained weights from external formats (e.g. converting a tiny PyTorch GPT model to binary checkpoint)
- [ ] **8.4** Implement top-k and top-p (nucleus) sampling strategies for generation diversity
- [ ] **8.5** Run a tiny language generation demo (GPT-2 style architecture)
- [ ] **8.6** Git commit: `feat: Phase 8 complete — LLM inference & KV-caching`

---

## Phase 9: Matrix Gaussian Elimination RL Agent
> **Goal**: Train a DQN agent to perform matrix reduction efficiently with integer shortcuts.

- [x] **9.1** Implement `GaussianEliminationEnv` supporting arbitrary matrix dimensions
- [x] **9.2** Implement `DQNAgent` utilizing our custom neural network library
- [x] **9.3** Implement Q-learning curriculum training levels
- [x] **9.4** Add standard Gauss-Jordan solver and step/fraction comparison
- [x] **9.5** Implement interactive terminal loop for custom matrix input
- [x] **9.6** Git commit: `feat: Phase 9 complete — Gaussian Elimination RL agent`

---

## Phase 10: Poker Reinforcement Learning Agent
> **Goal**: Train a Deep CFR agent via self-play to play Heads-Up Limit Texas Hold'em competitively.

- [x] **10.1** Implement C++20 zero-allocation hand combinations evaluators (`std::span` + stack raw arrays)
- [x] **10.2** Implement `TexasHoldemEnv` card deck, blinds, limit stakes, and round transitions (Pre-flop, Flop, Turn, River)
- [x] **10.3** Implement partial Fisher-Yates shuffle Monte Carlo equity rollouts and cash-equity round updates
- [x] **10.4** Create Regret and Policy replay buffers and dual network architectures
- [x] **10.5** Implement Regret Matching policy calculation and action sampler
- [x] **10.6** Implement external sampling Monte Carlo rollout traversals
- [x] **10.7** Verify compilation, baseline evaluations, and interactive heads-up play
- [x] **10.8** Git commit: `feat: Phase 10 complete — Texas Hold'em Deep CFR agent`

---

## Phase 11: Conditional Diffusion Model (DDPM)
> **Goal**: Train a conditional diffusion model (DDPM) on MNIST with interactive CLI visualization.

- [x] **11.1** Implement `DiffusionScheduler` for precomputed beta/alpha noise schedules
- [x] **11.2** Implement `ConditionalDiffusionModel` with sinusoidal time embeddings and one-hot class embeddings
- [x] **11.3** Implement batch noising on the CPU during DataLoader batch preparation
- [x] **11.4** Implement interactive training loop with graceful interrupt (SIGINT / Ctrl+C) and progress previews
- [x] **11.5** Implement step-by-step console denoising visualization (ASCII art progress)
- [x] **11.6** Implement custom sequence generation (e.g. 2026) stitched into PNG via Python helper
- [x] **11.7** Git commit: `feat: Phase 11 complete — MNIST Conditional Diffusion Model`


