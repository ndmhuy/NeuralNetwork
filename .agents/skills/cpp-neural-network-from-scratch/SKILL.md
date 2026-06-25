---
name: cpp-neural-network-from-scratch
description: |
  Build, extend, and debug a from-scratch C++17 Deep Learning library (namespace nn) that imitates PyTorch.
  Trigger when the user asks about:
    * Implementing tensor operations (matmul, transpose, reshape, view, elementwise)
    * Adding neural network layers (Linear, Conv, Dropout, BatchNorm, RNN, LSTM)
    * Implementing activation functions (ReLU, Sigmoid, Tanh, Softmax, LeakyReLU)
    * Building optimizers (SGD, Adam, RMSProp, Adagrad)
    * Implementing loss functions (MSE, CrossEntropy, BCE)
    * Forward/backward pass and manual backpropagation
    * Computational graph, autograd, automatic differentiation
    * Training loops, epochs, batches, learning rate scheduling
    * Porting C# neural network code to C++
    * Xavier/He/Kaiming weight initialization
    * Data loading, batching, shuffling for neural networks
    * Debugging gradient computation or vanishing/exploding gradients
    * NEON SIMD vectorization, cache-aligned allocators, tiled matmul
    * Metal GPU compute shaders, Apple M1 acceleration
    * Design patterns in neural network libraries
    * Thread pool parallelism for tensor operations
  Do NOT trigger for:
    * Using an existing ML library (PyTorch, TensorFlow, scikit-learn)
    * Python machine learning tasks
    * Statistical analysis or data visualization without neural networks
---

# C++ Neural Network From Scratch — Build & Extend Skill

This skill guides agents through building, extending, and debugging the `nn` namespace C++ Deep Learning library. The library is a faithful C++ port of the developer's [C# NeuralNetwork project](file:///Users/huynguyen/Projects/Perceptron), expanded with bare-metal performance (NEON SIMD, Metal GPU) and 13 design patterns.

## Prerequisites

Before using this skill, ensure:
1. Read [AGENTS.md](file:///Users/huynguyen/Documents/CS200-Cpp/AGENTS.md) for project rules and conventions.
2. Read [implementation_plan.md](file:///Users/huynguyen/Documents/CS200-Cpp/implementation_plan.md) for approved architecture.
3. Check [TASKS.md](file:///Users/huynguyen/Documents/CS200-Cpp/TASKS.md) for current progress.
4. The project compiles with CMake (`mkdir build && cd build && cmake .. && make`).

## Key Architecture Facts

```
Dtype:              float (32-bit) — 2× faster than double on M1 NEON
Namespace:          nn
Storage:            std::vector<float, AlignedAllocator<float, 128>>
Views:              std::shared_ptr<Storage> (Flyweight — shared backing data)
Compute:            Backend* strategy (CPUBackend default, MetalBackend optional)
Autograd:           Dynamic computational graph with GradFn nodes
SIMD:               ARM NEON float32x4_t (4 floats per instruction)
Threading:          ThreadPool singleton (8 threads on M1)
Matmul:             Tiled 32×32, NEON fma, parallel over M rows
GPU:                Metal compute shaders via Objective-C++ PIMPL bridge
Patterns:           13 total (see AGENTS.md for full mapping)
```

## Reference Architecture

```
nn::AlignedAllocator<T, 128>         # Cache-line aligned memory for M1
nn::ThreadPool                       # Singleton, 8 threads, parallelFor()
nn::Storage                          # Flyweight shared tensor data
nn::Device                           # Abstract Factory: cpu() / metal()

nn::Backend (abstract — Strategy)    # Compute interface
├── nn::CPUBackend                   # NEON SIMD + ThreadPool
└── nn::MetalBackend                 # Metal GPU (PIMPL bridge)

nn::Tensor                           # N-dim, float32, shared Storage
├── nn::Matrix                       # 2D: matmul, transpose, determinant
└── nn::Vector                       # 1D: dot, scale

nn::GradFn (abstract)                # Computational graph node
├── nn::AddBackward                  # ∂L/∂A = ∂L/∂C, ∂L/∂B = ∂L/∂C
├── nn::MatMulBackward               # ∂L/∂A = ∂L/∂C @ Bᵀ, ∂L/∂B = Aᵀ @ ∂L/∂C
└── nn::ActivationBackward           # ∂L/∂A = ∂L/∂C ⊙ f'(input)

nn::Layer (abstract — Template Method)
├── nn::Linear                       # y = Wx + b, Xavier init
├── nn::Activation (Factory Method)  # ReLU, Sigmoid, Tanh, LeakyReLU, Softmax
├── nn::Dropout                      # Random mask during training
└── nn::BatchNorm                    # Running mean/variance normalization

nn::Sequential (Chain of Responsibility)
nn::SequentialBuilder (Builder)

nn::Optimizer (abstract)
├── nn::SGD                          # With optional momentum
└── nn::Adam                         # Adaptive moment estimation

nn::Loss (abstract)
├── nn::MSELoss                      # Mean squared error
└── nn::CrossEntropyLoss             # Classification loss

nn::DataSample                       # (features, label) pair
nn::DataLoader (Iterator)            # Batching, shuffling, range-for

nn::TrainingCallback (Observer)
├── nn::PrintLogger
└── nn::EarlyStopping

nn::Checkpoint (Memento)             # Save/load model state

AddExpr, MulExpr (Proxy)             # Expression templates for lazy eval
```

## Step-by-Step: Adding a New Layer

### 1. Create Header File
```cpp
// include/nn/Layers/NewLayer.hpp
#pragma once
#include "nn/Layers/Layer.hpp"

namespace nn {
class NewLayer : public Layer {
public:
    explicit NewLayer(/* params */);
    ~NewLayer() override = default;

    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::vector<std::pair<Tensor*, Tensor*>> parameters() override;

private:
    Tensor lastInput_;
    // Learnable parameters + their gradients
};
} // namespace nn
```

### 2. Create Source File
```cpp
// src/Layers/NewLayer.cpp
#include "nn/Layers/NewLayer.hpp"

namespace nn {
NewLayer::NewLayer(/* params */) { /* Xavier/He init */ }

Tensor NewLayer::forward(const Tensor& input) {
    lastInput_ = input.clone();
    // Compute output — use matmul/operators that go through Backend
    return output;
}

Tensor NewLayer::backward(const Tensor& gradOutput) {
    // Compute param gradients, return input gradient
    return gradInput;
}

std::vector<std::pair<Tensor*, Tensor*>> NewLayer::parameters() {
    return { {&weight_, &weightGrad_}, {&bias_, &biasGrad_} };
}
} // namespace nn
```

### 3. Register in CMakeLists.txt
Add the `.cpp` to the source list.

### 4. Test
Verify forward shape, backward shape, and numerical gradient check.

## Step-by-Step: Adding a New Autograd Operation

### 1. Create GradFn subclass
```cpp
// include/nn/Autograd/NewOpBackward.hpp
#pragma once
#include "nn/Autograd/GradFn.hpp"

namespace nn {
class NewOpBackward : public GradFn {
public:
    NewOpBackward(Tensor* inputA, Tensor* inputB);

    std::vector<Tensor> backward(const Tensor& gradOutput) override;
    std::vector<Tensor*> inputs() override;
    std::string name() const override { return "NewOpBackward"; }

private:
    Tensor savedA_;  // Saved inputs for computing gradients
    Tensor savedB_;
};
} // namespace nn
```

### 2. Wire into Tensor operators
In the Tensor operator implementation, when `requiresGrad_` is true, create the GradFn node and attach it to the result tensor.

## C# to C++ Porting Patterns

```cpp
// C#: double → C++: float (performance decision!)
// C#: public double[] Data { get; private set; }
// C++:
private:
    std::shared_ptr<Storage> storage_;  // Flyweight
public:
    float* rawData() { return storage_->data() + offset_; }

// C#: public Tensor(params int[] shape)
// C++:
explicit Tensor(std::initializer_list<int> shape);

// C#: public virtual Tensor Clone()
// C++:
Tensor clone() const;  // Creates new Storage

// C#: public override Tensor Forward(Tensor input)
// C++:
Tensor forward(const Tensor& input) override;

// C#: Func<double, double> _func;
// C++:
std::function<float(float)> func_;

// C#: Random random = new Random();
// C++:
static thread_local std::mt19937 rng_{std::random_device{}()};
std::normal_distribution<float> dist(mean, std);

// C#: yield return (Weights, WeightGrad);
// C++:
return std::vector<std::pair<Tensor*, Tensor*>>{
    {&weights_, &weightGrad_}, {&bias_, &biasGrad_}
};

// C#: operator % for matmul
// C++: NEVER use %. Use named function:
Matrix result = matmul(A, B);
```

## Debugging Gradients

When training issues occur (loss not decreasing, NaN values, exploding gradients):

1. **Numerical gradient check**:
   ```
   For each parameter w:
     grad_numerical = (f(w+ε) - f(w-ε)) / (2ε)    where ε = 1e-4
     relative_error = |grad_analytical - grad_numerical| / max(|both|, 1e-7)
     PASS if relative_error < 1e-4
   ```

2. **Check gradient shapes**: `gradOutput` shape must match layer output shape at every backward step.

3. **Check learning rate**: SGD default `0.0001f`. Too high → divergence. Too low → no progress.

4. **Check initialization**: Xavier uses `std = sqrt(2.0f / (fan_in + fan_out))`.

5. **Check activation derivatives**: Common bug — computing sigmoid'(x) on post-activation values instead of pre-activation.

6. **Check autograd graph**: Print `tensor.gradFn()->name()` to verify the graph was built correctly.

## Performance Optimization Checklist

| Optimization | Where | Expected Speedup |
|:---|:---|:---|
| NEON SIMD elementwise | `CPUBackend::add/sub/mul/div` | 2-4× vs scalar |
| NEON SIMD matmul inner loop | `CPUBackend::matmul` | 2-3× vs scalar |
| Tiled matmul (32×32) | `CPUBackend::matmul` | 3-5× vs naive |
| Thread pool parallelism | Large ops (n > 4096) | 4-8× on 8 cores |
| Expression templates | `a + b * c` elimination | Avoid 1 temporary alloc |
| Metal GPU matmul | Matrices > 256×256 | 5-20× vs CPU for large |
| Aligned allocator | All tensor storage | Prevent cache line splits |

## Common Mistakes to Avoid

> [!WARNING]
> - **Using double**: All tensor data MUST be `float`. Double is 2× slower and breaks Metal.
> - **Object slicing**: Store layers as `std::unique_ptr<Layer>`, never by value.
> - **Dangling views**: Views share `Storage` via `shared_ptr` — safe as long as any Tensor holds a ref.
> - **Wrong matmul operator**: Use `matmul()` function, NOT `operator%` (C# quirk).
> - **Using `rand()`**: Always use `<random>` with `std::mt19937`.
> - **Forgetting to zero gradients**: After `optimizer.step()`, call `optimizer.zeroGrad()`.
> - **Non-aligned memory**: All Storage must use `AlignedAllocator<float, 128>` for NEON.
> - **Missing virtual destructor**: ALL base classes (Layer, Backend, Optimizer, Loss, GradFn, TrainingCallback) need `virtual ~ClassName() = default;`.
