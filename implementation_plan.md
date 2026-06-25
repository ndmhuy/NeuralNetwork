# CS200 C++ Deep Learning Library — Architecture, Spec & Tasks

> A from-scratch C++20 Deep Learning library (`namespace nn`) with bare-metal performance, GPU acceleration, and 13 design patterns. Ported from the [C# NeuralNetwork](file:///Users/huynguyen/Projects/Perceptron) project, expanded to follow PyTorch API conventions.

---

## Resolved Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **Numeric type** | `float` (32-bit) | 2× faster on M1 NEON (matmul: 10.7ms vs 22.3ms for 512²; elementwise: 1.86× speedup). Metal GPU has limited double support. PyTorch defaults to float32. |
| **Backend** | Abstraction (Strategy pattern) | CPU+NEON default, Metal optional. Portable but showcases GPU on Mac. |
| **Dependencies** | Zero external | Pure C++ stdlib + Apple system frameworks (Metal, Accelerate). Google Test NOT used — custom assertions in `main.cpp`. |
| **Scope** | Incremental learning project | 4 phases. Each phase is a self-contained milestone. Agents orient and hardcode. |
| **Computational graph** | Dynamic (define-by-run) | Like PyTorch: each operation records itself; `backward()` traverses in reverse topological order. Replaces manual per-layer backward. |
| **Metal toolchain** | Installing (688MB download) | `xcodebuild -downloadComponent MetalToolchain` — in progress. |

---

## Class Diagram

```mermaid
classDiagram
    direction TB

    %% ─── Infrastructure Layer ───
    class AlignedAllocator~T~ {
        <<template>>
        +allocate(n) T*
        +deallocate(p, n)
    }

    class ThreadPool {
        <<Singleton>>
        -workers_ : vector~thread~
        -queue_ : deque~Task~
        -mutex_ : mutex
        +instance() ThreadPool&
        +parallelFor(begin, end, body)
        +enqueue(task) future
        +shutdown()
    }

    class Device {
        <<Abstract Factory>>
        -type_ : DeviceType
        +cpu() Device$
        +metal() Device$
        +type() DeviceType
        +createBackend() unique_ptr~Backend~
    }

    %% ─── Compute Backend Layer (Strategy) ───
    class Backend {
        <<interface>>
        +add(a, b, out, n)*
        +sub(a, b, out, n)*
        +mul(a, b, out, n)*
        +div(a, b, out, n)*
        +scalarMul(a, s, out, n)*
        +matmul(A, B, C, M, K, N)*
        +applyFunc(in, out, n, f)*
        +name() string*
    }

    class CPUBackend {
        -TILE_SIZE : int = 32
        -PARALLEL_THRESHOLD : int = 4096
        +add(a, b, out, n)
        +matmul(A, B, C, M, K, N)
        +name() string
    }

    class MetalBackend {
        -impl_ : unique_ptr~Impl~
        +MetalBackend()
        +matmul(A, B, C, M, K, N)
        +name() string
    }

    Backend <|.. CPUBackend
    Backend <|.. MetalBackend
    Device --> Backend : creates

    %% ─── Autograd Engine (Computational Graph) ───
    class GradFn {
        <<interface>>
        +backward(gradOutput) vector~Tensor~*
        +inputs() vector~Tensor*~*
        +name() string*
    }

    class AddBackward {
        -savedA_ : Tensor*
        -savedB_ : Tensor*
        +backward(gradOutput) vector~Tensor~
    }

    class MatMulBackward {
        -savedA_ : Tensor
        -savedB_ : Tensor
        +backward(gradOutput) vector~Tensor~
    }

    class ActivationBackward {
        -savedInput_ : Tensor
        -derivative_ : function
        +backward(gradOutput) vector~Tensor~
    }

    GradFn <|.. AddBackward
    GradFn <|.. MatMulBackward
    GradFn <|.. ActivationBackward

    %% ─── Tensor Core Layer ───
    class Storage {
        <<Flyweight>>
        -data_ : vector~float, AlignedAllocator~
        +data() float*
        +size() int
    }

    class Tensor {
        -storage_ : shared_ptr~Storage~
        -shape_ : vector~int~
        -strides_ : vector~int~
        -offset_ : int
        -requiresGrad_ : bool
        -grad_ : unique_ptr~Tensor~
        -gradFn_ : shared_ptr~GradFn~
        -backend_ : Backend*
        +Tensor(shape)
        +Tensor(data, shape)
        +operator()(indices) float&
        +rank() int
        +size() int
        +shape() vector~int~
        +reshape(newShape)
        +view(newShape) Tensor
        +clone() Tensor
        +apply(func) Tensor
        +backward()
        +grad() Tensor&
        +requiresGrad(flag)
        +rawData() float*
    }

    class Matrix {
        +Matrix(rows, cols)
        +rows() int
        +cols() int
        +transpose() Matrix
        +determinant() float
        +rowView(i) Vector
        +colView(j) Vector
        +identity(size) Matrix$
    }

    class Vector {
        +Vector(dimension)
        +dimension() int
        +dot(A, B) float$
        +transpose() Vector
        +scaleInPlace(s)
    }

    Tensor *-- Storage : shared_ptr
    Tensor --> Backend : delegates math
    Tensor --> GradFn : gradFn_
    Tensor <|-- Matrix
    Tensor <|-- Vector

    %% ─── Expression Templates (Proxy) ───
    class AddExpr~LHS, RHS~ {
        <<Proxy>>
        -lhs_ : const LHS&
        -rhs_ : const RHS&
        +operator[](i) float
        +size() int
        +eval() Tensor
    }

    class MatMulExpr {
        <<Proxy>>
        -a_ : const Matrix&
        -b_ : const Matrix&
        +eval() Matrix
    }

    Tensor ..> AddExpr : "operator+ returns"
    Matrix ..> MatMulExpr : "matmul() returns"

    %% ─── Neural Network Layer ───
    class Layer {
        <<Template Method>>
        #training_ : bool
        +forward(input) Tensor*
        +backward(gradOutput) Tensor*
        +parameters() vector~pair~*
        +setTraining(mode)
    }

    class Linear {
        -weights_ : Tensor
        -bias_ : Tensor
        -weightGrad_ : Tensor
        -biasGrad_ : Tensor
        -lastInput_ : Tensor
        +Linear(inputSize, outputSize)
        +forward(input) Tensor
        +backward(gradOutput) Tensor
        +parameters() vector~pair~
    }

    class Activation {
        <<Factory Method>>
        -func_ : function~float,float~
        -funcDeriv_ : function~float,float~
        -lastInput_ : Tensor
        +ReLU() unique_ptr~Activation~$
        +Sigmoid() unique_ptr~Activation~$
        +Tanh() unique_ptr~Activation~$
        +LeakyReLU(alpha) unique_ptr~Activation~$
        +forward(input) Tensor
        +backward(gradOutput) Tensor
    }

    class Dropout {
        -probability_ : float
        -mask_ : Tensor
        +Dropout(p)
        +forward(input) Tensor
        +backward(gradOutput) Tensor
    }

    class BatchNorm {
        -gamma_ : Tensor
        -beta_ : Tensor
        -runningMean_ : Tensor
        -runningVar_ : Tensor
        +BatchNorm(features)
        +forward(input) Tensor
        +backward(gradOutput) Tensor
    }

    Layer <|-- Linear
    Layer <|-- Activation
    Layer <|-- Dropout
    Layer <|-- BatchNorm
    Linear --> Tensor : uses

    %% ─── Model Layer ───
    class Sequential {
        <<Chain of Responsibility>>
        -layers_ : vector~unique_ptr~Layer~~
        +add(layer)
        +forward(input) Tensor
        +backward(gradOutput)
        +parameters() vector~pair~
        +setTraining(mode)
    }

    class SequentialBuilder {
        <<Builder>>
        -layers_ : vector~unique_ptr~Layer~~
        +add~T~(args) SequentialBuilder&
        +add(layer) SequentialBuilder&
        +build() Sequential
    }

    Sequential *-- Layer : owns (unique_ptr)
    SequentialBuilder ..> Sequential : builds

    %% ─── Loss Functions ───
    class Loss {
        <<interface>>
        #lastPredicted_ : Tensor
        #lastTarget_ : Tensor
        +compute(predicted, target) float*
        +gradient() Tensor*
    }

    class MSELoss {
        +compute(predicted, target) float
        +gradient() Tensor
    }

    class CrossEntropyLoss {
        +compute(predicted, target) float
        +gradient() Tensor
    }

    Loss <|.. MSELoss
    Loss <|.. CrossEntropyLoss

    %% ─── Optimizer Layer ───
    class Optimizer {
        <<interface>>
        #lr_ : float
        +step(parameters)*
        +zeroGrad(parameters)*
    }

    class SGD {
        -momentum_ : float
        -velocities_ : vector~Tensor~
        +SGD(lr, momentum)
        +step(parameters)
        +zeroGrad(parameters)
    }

    class Adam {
        -beta1_ : float
        -beta2_ : float
        -epsilon_ : float
        -t_ : int
        -m_ : vector~Tensor~
        -v_ : vector~Tensor~
        +Adam(lr, beta1, beta2, eps)
        +step(parameters)
    }

    Optimizer <|.. SGD
    Optimizer <|.. Adam

    %% ─── Data Layer ───
    class DataSample {
        +features : Tensor
        +label : Tensor
        +DataSample(features, label)
    }

    class DataLoader {
        <<Iterator>>
        -samples_ : vector~DataSample~
        -batchSize_ : int
        -rng_ : mt19937
        +DataLoader(samples, batchSize)
        +shuffle()
        +size() int
        +begin() BatchIterator
        +end() BatchIterator
    }

    class BatchIterator {
        +operator*() vector~DataSample*~
        +operator++() BatchIterator&
        +operator!=(other) bool
    }

    DataLoader *-- DataSample
    DataLoader ..> BatchIterator

    %% ─── Training Infrastructure ───
    class TrainingCallback {
        <<Observer>>
        +onEpochBegin(epoch)*
        +onEpochEnd(epoch, loss)*
        +onBatchEnd(batch, loss)*
        +shouldStop() bool*
    }

    class PrintLogger {
        +onEpochEnd(epoch, loss)
    }

    class EarlyStopping {
        -patience_ : int
        -bestLoss_ : float
        -counter_ : int
        +onEpochEnd(epoch, loss)
        +shouldStop() bool
    }

    class Checkpoint {
        <<Memento>>
        +save(model, path)
        +load(model, path)
    }

    TrainingCallback <|.. PrintLogger
    TrainingCallback <|.. EarlyStopping
```

---

## SPEC — Constants, APIs & Behavioral Rules

### 1. Numeric Constants

```
Dtype:                      float (32-bit IEEE 754)
Default Learning Rate:      0.0001f (SGD), 0.001f (Adam)
Adam β₁:                   0.9f
Adam β₂:                   0.999f
Adam ε:                    1e-8f
Xavier Init Std:            sqrt(2.0f / (fan_in + fan_out))
He/Kaiming Init Std:        sqrt(2.0f / fan_in)
Dropout Default p:          0.5f
BatchNorm ε:               1e-5f
BatchNorm momentum:         0.1f
Gradient Clip Threshold:    5.0f (optional)
```

### 2. Memory & Performance Constants (Apple M1)

```
Cache Line Size:            128 bytes (M1-specific)
Allocator Alignment:        128 bytes (match cache line)
NEON Register Width:        128 bits = 4 × float32
Matmul Tile Size:           32×32 floats (fits L1 cache: 32×32×4 = 4KB)
Thread Pool Size:           8 threads (M1 has 4P + 4E cores)
Parallel Threshold:         4096 elements (below this, scalar is faster)
Metal Dispatch Threshold:   65536 elements (below this, CPU is faster)
Storage Alignment:          16 bytes minimum (NEON requirement)
```

### 3. Tensor Storage Rules

```
1. Storage is row-major, contiguous by default.
2. Tensors share storage via std::shared_ptr<Storage> (Flyweight pattern).
3. Views (reshape, view, rowView, colView) create new Tensor objects
   pointing to the same Storage — they do NOT copy data.
4. Views must NOT outlive their parent Storage.
5. clone() always creates a new Storage with independent data.
6. All Storage uses AlignedAllocator<float, 128> for cache alignment.
7. Contiguity check: strides must equal computed strides from shape.
8. reshape() is only allowed on contiguous, full-data tensors.
9. Tensor indexing: operator()(initializer_list<int>) for N-dim access.
10. Matrix uses operator()(int i, int j) for 2D access.
11. Vector uses operator[](int i) for 1D access.
```

### 4. Computational Graph Rules

```
1. Tensors with requiresGrad(true) track their creation operation in gradFn_.
2. Operations on grad-tracking tensors return new tensors with GradFn attached.
3. backward() performs reverse-mode automatic differentiation:
   a. Topological sort of the computation graph (DFS from output).
   b. Process nodes in reverse order, accumulating gradients.
   c. Each GradFn::backward() returns gradients for its inputs.
4. Leaf tensors (created by user, not by operations) accumulate gradients in grad_.
5. Non-leaf tensor gradients are transient (freed after backward pass).
6. backward() can only be called on scalar tensors (size == 1) without explicit grad.
7. Calling backward() a second time without retaining graph raises an error.
8. zeroGrad() clears all .grad_ fields on leaf tensors.
```

### 5. Layer Contract

```
1. Every Layer subclass MUST implement forward() and backward().
2. forward() receives const Tensor& input, returns Tensor output.
3. backward() receives const Tensor& gradOutput (same shape as forward output),
   returns Tensor gradInput (same shape as forward input).
4. Layers with learnable parameters MUST override parameters(),
   returning vector<pair<Tensor*, Tensor*>> of (param, grad) pairs.
5. Layers MUST cache their input during forward() for use in backward().
6. training_ flag controls behavior of Dropout (drop vs pass-through)
   and BatchNorm (running stats vs batch stats).
```

### 6. Optimizer Contract

```
1. step(params) updates each param using its grad: param -= lr * f(grad).
2. zeroGrad(params) sets all grad tensors to zero.
3. SGD with momentum: velocity = momentum * velocity + grad;
   param -= lr * velocity.
4. Adam: m = β₁*m + (1-β₁)*grad; v = β₂*v + (1-β₂)*grad²;
   m̂ = m/(1-β₁^t); v̂ = v/(1-β₂^t); param -= lr * m̂/(√v̂ + ε).
5. Optimizers must NOT own the parameters — they receive references.
```

### 7. Operator Conventions

```
operator+   → Element-wise addition (Tensor + Tensor)
operator-   → Element-wise subtraction
operator*   → Element-wise multiplication (Hadamard product) for Tensor*Tensor
operator*   → Scalar multiplication for Tensor*float or float*Tensor
operator/   → Element-wise division
matmul()    → Matrix multiplication (named function, NOT operator%)
operator()  → N-dim indexing
operator[]  → 1D indexing (Vector only)
```

### 8. Backend Dispatch Rules

```
1. All arithmetic operations on Tensor data go through Backend*.
2. Tensor holds a static Backend* defaultBackend_ (set once at startup).
3. CPUBackend is always available and is the default.
4. MetalBackend requires Metal framework and is optional.
5. Operations below PARALLEL_THRESHOLD (4096) run single-threaded.
6. Operations below METAL_THRESHOLD (65536) stay on CPU even if Metal is active.
7. Backend::matmul() uses tiled algorithm (32×32 blocks).
8. Backend::add/sub/mul/div use NEON SIMD (4 floats per instruction).
```

### 9. Training Loop Protocol

```cpp
// Standard training protocol (PyTorch-style):
for (int epoch = 0; epoch < maxEpochs; ++epoch) {
    dataLoader.shuffle();
    float epochLoss = 0.0f;
    for (auto& batch : dataLoader.batches(batchSize)) {
        // 1. Forward pass
        Tensor output = model.forward(batch.features);
        // 2. Compute loss
        float loss = lossFn.compute(output, batch.label);
        // 3. Get loss gradient
        Tensor grad = lossFn.gradient();
        // 4. Backward pass
        model.backward(grad);
        // 5. Update parameters
        optimizer.step(model.parameters());
        // 6. Zero gradients
        optimizer.zeroGrad(model.parameters());
        epochLoss += loss;
    }
    // 7. Notify callbacks
    for (auto& cb : callbacks) cb->onEpochEnd(epoch, epochLoss);
}
```

---

## Computational Graph — Autograd Engine Design

The C# original had manual `Backward()` per layer. The C++ version adds a proper computational graph for automatic differentiation, matching PyTorch's dynamic graph.

### How It Works

```
Forward Pass: y = relu(W₂ · relu(W₁ · x + b₁) + b₂)

Graph built automatically:

  x ──┐
       ├─ MatMul ──┐
  W₁ ──┘           ├─ Add ── ReLU ──┐
  b₁ ──────────────┘                ├─ MatMul ──┐
  W₂ ───────────────────────────────┘           ├─ Add ── ReLU ── output
  b₂ ──────────────────────────────────────────┘

Each operation node (MatMul, Add, ReLU) is a GradFn object.
Each GradFn stores references to its input tensors (for computing gradients).

Backward Pass: backward() on output triggers reverse traversal:
  1. Topological sort: [output, ReLU₂, Add₂, MatMul₂, ReLU₁, Add₁, MatMul₁]
  2. Reverse order: process MatMul₁ first, output last
  3. Each node computes gradients w.r.t. its inputs
  4. Leaf tensors (x, W₁, b₁, W₂, b₂) accumulate gradients
```

### GradFn Node Types

| GradFn | Forward | Backward: ∂L/∂inputs |
|--------|---------|----------------------|
| `AddBackward` | `C = A + B` | `∂L/∂A = ∂L/∂C`, `∂L/∂B = ∂L/∂C` |
| `SubBackward` | `C = A - B` | `∂L/∂A = ∂L/∂C`, `∂L/∂B = -∂L/∂C` |
| `MulBackward` | `C = A * B` | `∂L/∂A = ∂L/∂C ⊙ B`, `∂L/∂B = ∂L/∂C ⊙ A` |
| `MatMulBackward` | `C = A @ B` | `∂L/∂A = ∂L/∂C @ Bᵀ`, `∂L/∂B = Aᵀ @ ∂L/∂C` |
| `ScalarMulBackward` | `C = s * A` | `∂L/∂A = s * ∂L/∂C` |
| `ReLUBackward` | `C = max(0, A)` | `∂L/∂A = ∂L/∂C ⊙ (A > 0)` |
| `SigmoidBackward` | `C = σ(A)` | `∂L/∂A = ∂L/∂C ⊙ C ⊙ (1 - C)` |
| `TanhBackward` | `C = tanh(A)` | `∂L/∂A = ∂L/∂C ⊙ (1 - C²)` |

### Integration with Layers

The computational graph works alongside layers — layers use graph-tracked tensor operations internally:

```cpp
// Linear::forward() — operations auto-record in graph
Tensor Linear::forward(const Tensor& input) {
    // matmul and operator+ create GradFn nodes automatically
    return matmul(weights_, input) + bias_;
    // Returns tensor with gradFn_ = AddBackward → MatMulBackward
}
// No manual backward() needed if using autograd!
// But we keep backward() for pedagogical clarity and as fallback.
```

---

## Tasks — Phased Learning Plan

### Phase 1: Core Foundation
> **Goal**: Library compiles and trains a simple network, matching the C# demo output.

- [ ] **1.1** Initialize git repo, create `CMakeLists.txt` (C++20, `add_executable`)
- [ ] **1.2** Create `.gitignore` (build/, .DS_Store, *.o, *.dSYM)
- [ ] **1.3** Implement `AlignedAllocator<T, 128>` in `include/nn/Core/AlignedAllocator.hpp`
- [ ] **1.4** Implement `Storage` class (shared ref-counted storage with AlignedAllocator)
- [ ] **1.5** Implement `Tensor` class — constructors, shape, strides, offset, indexing, clone, reshape, view
- [ ] **1.6** Implement `Backend` abstract interface (pure virtual add/sub/mul/div/matmul/applyFunc)
- [ ] **1.7** Implement `CPUBackend` — scalar (non-SIMD) implementations of all Backend methods
- [ ] **1.8** Wire Tensor operators (+, -, *, /) to delegate through CPUBackend
- [ ] **1.9** Implement `Matrix` subclass — rows, cols, transpose, identity, rowView, colView, determinant
- [ ] **1.10** Implement `matmul()` free function (naive triple-loop, through Backend)
- [ ] **1.11** Implement `Vector` subclass — dimension, dot product, scale, swap
- [ ] **1.12** Implement `Layer` abstract base class (forward, backward, parameters, training flag)
- [ ] **1.13** Implement `Linear` layer (weights, bias, Xavier init, forward, backward, parameters)
- [ ] **1.14** Implement `Activation` layer with Factory Methods: ReLU, Sigmoid, Tanh
- [ ] **1.15** Implement `Sequential` model (vector of unique_ptr<Layer>, forward, backward, parameters)
- [ ] **1.16** Implement `Optimizer` abstract base, `SGD` optimizer (step + zeroGrad)
- [ ] **1.17** Implement `DataSample` and `DataLoader` (load, shuffle, index access)
- [ ] **1.18** Implement `main.cpp` — y=x² regression demo matching C# Program.cs
- [ ] **1.19** Build and test: `mkdir build && cd build && cmake .. && make && ./nn_demo`
- [ ] **1.20** Verify training converges — loss should decrease over 200 epochs
- [ ] **1.21** Git commit: `feat: Phase 1 complete — core foundation`

---

### Phase 2: Bare-Metal Performance
> **Goal**: NEON SIMD, thread pool, tiled matmul. Measurable speedup over Phase 1.

- [ ] **2.1** Add NEON SIMD to `CPUBackend::add()` — `float32x4_t` with 4-wide vectorization
- [ ] **2.2** Add NEON SIMD to `CPUBackend::sub()`, `mul()`, `div()`, `scalarMul()`
- [ ] **2.3** Add NEON SIMD to `CPUBackend::matmul()` — inner loop with `vfmaq_f32` (fused multiply-add)
- [ ] **2.4** Implement tiled matmul in CPUBackend (32×32 block size for L1 cache)
- [ ] **2.5** Implement `ThreadPool` singleton (std::thread workers, mutex+condvar task queue)
- [ ] **2.6** Add `ThreadPool::parallelFor()` — splits range across workers
- [ ] **2.7** Integrate parallelFor into CPUBackend for ops with n > 4096
- [ ] **2.8** Implement expression templates: `AddExpr<LHS, RHS>`, `MulExpr`, `ScalarMulExpr`
- [ ] **2.9** Wire Tensor operators to return expression templates, evaluate on assignment
- [ ] **2.10** Add benchmark harness in `main.cpp` — compare Phase 1 vs Phase 2 training time
- [ ] **2.11** Git commit: `perf: Phase 2 complete — NEON SIMD + threading`

---

### Phase 3: Design Patterns & Features
> **Goal**: Showcase all 13 design patterns. Add autograd, loss functions, advanced layers.

- [ ] **3.1** Implement `GradFn` abstract base class (backward, inputs, name)
- [ ] **3.2** Implement `AddBackward`, `SubBackward`, `MulBackward` GradFn nodes
- [ ] **3.3** Implement `MatMulBackward` GradFn node
- [ ] **3.4** Implement `ActivationBackward` GradFn nodes (ReLU, Sigmoid, Tanh)
- [ ] **3.5** Add `requiresGrad_`, `grad_`, `gradFn_` fields to Tensor
- [ ] **3.6** Wire Tensor operators to create GradFn nodes when requiresGrad is true
- [ ] **3.7** Implement `Tensor::backward()` — topological sort + reverse traversal
- [ ] **3.8** Implement `Loss` abstract base class (compute, gradient)
- [ ] **3.9** Implement `MSELoss` (mean squared error with gradient)
- [ ] **3.10** Implement `CrossEntropyLoss` (with softmax + log-likelihood)
- [ ] **3.11** Implement `Dropout` layer (random mask during training, pass-through during eval)
- [ ] **3.12** Implement `BatchNorm` layer (running mean/var, gamma/beta)
- [ ] **3.13** Implement `Adam` optimizer (moment estimates, bias correction)
- [ ] **3.14** Implement `SequentialBuilder` (fluent API: `.add<Linear>(1,32).add(Activation::ReLU()).build()`)
- [ ] **3.15** Implement `TrainingCallback` interface + `PrintLogger` + `EarlyStopping`
- [ ] **3.16** Implement `Checkpoint` (save/load model weights to binary file)
- [ ] **3.17** Implement `Device` enum + factory (Device::cpu(), Device::metal())
- [ ] **3.18** Implement `DataLoader` iterator (`begin()`/`end()`, range-for over batches)
- [ ] **3.19** Add `LeakyReLU(alpha)` and `Softmax` activation functions
- [ ] **3.20** Update `main.cpp` — demo all patterns with comments identifying each one
- [ ] **3.21** Verify autograd gradients with numerical gradient check (ε=1e-4)
- [ ] **3.22** Git commit: `feat: Phase 3 complete — 13 design patterns + autograd`

---

### Phase 4: Metal GPU Acceleration
> **Goal**: GPU-accelerated matrix multiplication on Apple M1. CPU vs GPU benchmark.

- [ ] **4.1** Create `MetalBackend.hpp` with PIMPL pattern (hide Objective-C++ behind `struct Impl`)
- [ ] **4.2** Create `MetalBackend.mm` — Objective-C++ bridge to Metal API
- [ ] **4.3** Initialize Metal device, command queue, compile pipeline state
- [ ] **4.4** Write `matmul.metal` compute shader (threadgroup tiling for shared memory)
- [ ] **4.5** Implement `MetalBackend::matmul()` — allocate buffers, dispatch compute, read results
- [ ] **4.6** Leverage M1 unified memory — use `MTLResourceStorageModeShared` for zero-copy
- [ ] **4.7** Add elementwise shaders (add, mul, apply) to `ops.metal`
- [ ] **4.8** Wire `Device::metal()` to create MetalBackend
- [ ] **4.9** Update CMakeLists.txt — compile `.mm` files, link Metal.framework
- [ ] **4.10** Add CPU vs GPU benchmark in `main.cpp` (sweep matrix sizes 64–2048)
- [ ] **4.11** Git commit: `feat: Phase 4 complete — Metal GPU acceleration`

---

## Design Pattern Verification Checklist

| # | Pattern | Class(es) | How to Verify |
|---|---------|-----------|---------------|
| 1 | **Strategy** | `Backend` → `CPUBackend`, `MetalBackend` | Swap backend at runtime, same result |
| 2 | **Abstract Factory** | `Device::createBackend()` | `Device::cpu()` creates CPUBackend, `Device::metal()` creates MetalBackend |
| 3 | **Template Method** | `Layer::forward()` skeleton | Base class defines lifecycle, subclasses override core logic |
| 4 | **Factory Method** | `Activation::ReLU()`, `::Sigmoid()`, `::Tanh()` | Static methods return configured instances |
| 5 | **Chain of Responsibility** | `Sequential::forward()` | Each layer processes input, passes result to next |
| 6 | **Observer** | `TrainingCallback` subscriptions | Logger prints, EarlyStopping halts training |
| 7 | **Singleton** | `ThreadPool::instance()` | Only one pool exists, reused across all operations |
| 8 | **Builder** | `SequentialBuilder` | Fluent API builds complex Sequential from chained calls |
| 9 | **Flyweight** | `Storage` shared via `shared_ptr` | Multiple views/tensors share one allocation |
| 10 | **Memento** | `Checkpoint::save()`/`load()` | Save model, modify weights, load restores original |
| 11 | **CRTP** | `TensorBase<Derived>` | Hot-path ops use static dispatch (no vtable) |
| 12 | **Proxy** | Expression templates (`AddExpr`, etc.) | `a + b * c` creates no temporaries until assignment |
| 13 | **Iterator** | `DataLoader::begin()`/`end()` | `for (auto& batch : loader)` works |
