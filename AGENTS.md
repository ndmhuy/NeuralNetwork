# AGENTS.md — CS200 C++ Deep Learning Library

> This file contains critical guidelines, pre-instructions, and compact context for AI agents working on this project. **Read this file FIRST before any task.**

---

## ⚡ Quick Context (Read This First — Saves Context Window)

> [!IMPORTANT]
> **PROJECT SUMMARY IN 30 SECONDS**
>
> **What**: A from-scratch C++20 Deep Learning library (header + source), imitating PyTorch. Ported & expanded from the developer's prior [C# NeuralNetwork project](file:///Users/huynguyen/Projects/Perceptron).
> **Build**: CMake (modern). `mkdir build && cd build && cmake .. && make`.
> **Architecture**: 6 layers — Infrastructure → Compute → Autograd → Tensor → Neural Network → User API.
> **Namespace**: `nn` (all library code lives under `namespace nn`).
> **Dtype**: `float` (32-bit) — 2× faster than double on M1 NEON (benchmarked).
> **Patterns**: 13 design patterns (Strategy, Abstract Factory, Template Method, Factory Method, Chain of Responsibility, Observer, Singleton, Builder, Flyweight, Memento, CRTP, Proxy/Expression Templates, Iterator).
> **GPU**: Optional Metal backend for Apple M1 (unified memory, zero-copy).
> **Dependencies**: Zero — pure C++ stdlib + Apple system frameworks.
> **Key Files**:
> - `AGENTS.md` — Agent instructions (this file).
> - `implementation_plan.md` — Architecture decisions and user-approved plan.
> - `TASKS.md` — Phase-based task checklist with progress tracking.
> - `README.md` — Project documentation and usage examples.
> - `prompts.md` — AI prompt tracking for usage declaration.
> - `logs/agent_history.log` — Append your work summary after every task.

### Architecture — Ported from C# and Expanded

The original C# project ([Perceptron](file:///Users/huynguyen/Projects/Perceptron)) has been faithfully translated and expanded into idiomatic C++20 with performance and design pattern focus:

```
C# Original                         C++ Target (namespace nn)
─────────────────────────────────    ─────────────────────────────────
                                     nn::AlignedAllocator (cache-line aligned, 128B M1)
                                     nn::ThreadPool (Singleton, 8 threads)
                                     nn::Storage (Flyweight, shared ref-counted data)
                                     nn::Device (Abstract Factory: CPU/Metal)
                                     nn::Backend (Strategy: CPUBackend / MetalBackend)

Tensor (base, N-dim)                 nn::Tensor (N-dim, float32, NEON-accelerated)
├── Matrix : Tensor (2D)             nn::Matrix : nn::Tensor (matmul via Backend)
└── Vector : Tensor (1D)             nn::Vector : nn::Tensor (NEON dot product)

                                     nn::GradFn (Computational Graph — autograd)
                                     ├── nn::AddBackward, SubBackward, MulBackward
                                     ├── nn::MatMulBackward
                                     └── nn::ActivationBackward (ReLU, Sigmoid, Tanh)

Layer (abstract)                     nn::Layer (Template Method)
├── Linear : Layer                   nn::Linear : nn::Layer
├── Activation : Layer               nn::Activation : nn::Layer (Factory Method)
│                                    nn::Dropout : nn::Layer
│                                    nn::BatchNorm : nn::Layer
│
NeuralNetwork                        nn::Sequential (Chain of Responsibility)
                                     nn::SequentialBuilder (Builder pattern)

SGD                                  nn::Optimizer (abstract) → nn::SGD, nn::Adam

DataSample + DatasetLoader           nn::DataSample + nn::DataLoader (Iterator)

                                     nn::Loss (abstract) → nn::MSELoss, nn::CrossEntropyLoss
                                     nn::TrainingCallback (Observer) → PrintLogger, EarlyStopping
                                     nn::Checkpoint (Memento — save/load model)

Expression Templates                 nn::AddExpr, MulExpr, MatMulExpr (Proxy — lazy eval)
```

### C# → C++ Translation Reference

| C# Concept | C++ Equivalent |
| :--- | :--- |
| `double[] Data` (managed array) | `std::vector<float, AlignedAllocator<float>>` via `Storage` |
| `params int[] shape` | `std::initializer_list<int>` or `std::vector<int>` |
| `Func<double, double>` | `std::function<float(float)>` |
| `IEnumerable<(Tensor, Tensor)>` | `std::vector<std::pair<Tensor*, Tensor*>>` |
| `yield return` | Return `std::vector` or use iterator pattern |
| `virtual` / `override` | `virtual` / `override` (same keywords) |
| `abstract class` | Pure virtual class (`= 0`) |
| Properties (`get; set;`) | Private fields + getter/setter methods (use sparingly) |
| Operator `%` (matrix multiply) | `matmul()` named function (NOT operator%) |
| `Clone()` | Deep copy constructor or explicit `.clone()` method |
| `Array data` constructor | Constructor from `std::vector<float>` + shape |
| `Random` | `std::mt19937` + `std::normal_distribution<float>` |

### Core Constants & Defaults

```
Dtype:                  float (32-bit IEEE 754)
Default Learning Rate:  0.0001f (SGD), 0.001f (Adam)
Xavier Init Std:        sqrt(2.0f / (fan_in + fan_out))
Cache Line Size:        128 bytes (M1-specific)
Allocator Alignment:    128 bytes
NEON Width:             128 bits = 4 × float32
Matmul Tile Size:       32×32 floats
Thread Pool:            8 threads
Parallel Threshold:     4096 elements
Metal Threshold:        65536 elements
```

---

## Critical Compliance Directives for AI Agents

> [!IMPORTANT]
> **MANDATORY RULES FOR AGENT EXECUTION**
>
> 1. **Prompt Logging**: Always log the prompt history to a file. Keep a clear record of the instructions, prompts, and keywords used, as this is required for the AI Usage Declaration.
>
> 2. **Plan Adherence**: Follow the agreed-upon plan in `implementation_plan.md`. If you need to deviate from the plan for any reason, you must inform the user and wait for approval before proceeding.
>
> 3. **C++ Standard & Design**: All C++ code must be written in **strict C++20**. The codebase must follow OOP principles and showcase the 13 design patterns documented in the plan.
>
> 4. **Version Control**: Make a `git commit` at every step or upon completing a task. If a Git repository does not exist in the working directory, initialize one (`git init`) before doing any work.
>
> 5. **Auto-update README**: After completing any milestone, automatically update the `README.md` in the root folder with the AI Usage Declaration and any other relevant information.
>
> 6. **Implementation Plan**: Architecture decisions are documented in `implementation_plan.md`. This is the source of truth.
>
> 7. **Task Tracking**: Update `TASKS.md` as you complete tasks (`[ ]` → `[x]`).
>
> 8. **Prompt Logging File**: Maintain a `prompts.md` file tracking the specific prompts used during implementation.

---

## Technical Stack

| Component | Technology |
| :--- | :--- |
| **Language** | C++20 |
| **Dtype** | `float` (32-bit) — 2× faster on M1 NEON vs double |
| **Build System** | CMake (≥ 3.16) |
| **Testing** | Custom `main.cpp` demos + numerical gradient checks |
| **Dependencies** | None (pure C++ stdlib + Apple system frameworks) |
| **SIMD** | ARM NEON (`arm_neon.h`) — 4 floats per instruction |
| **Threading** | `std::jthread` + custom ThreadPool (8 cores) |
| **GPU** | Apple Metal (optional, via Objective-C++ bridge) |

---

## C++20 Modern Features & Guidelines

To leverage C++20 for performance, safety, and readability, follow these guidelines:

1. **`std::span` (Unified contiguous views)**:
   - Use `std::span<const float>` and `std::span<float>` (from `<span>`) to pass contiguous blocks of memory to and from computation backends (e.g., `Backend::matmul`, element-wise operations).
   - This decouples the backend math routines from the high-level `Tensor` metadata structure, providing bounds-checked safety in debug builds without runtime overhead in release.

2. **Concepts & Constraints**:
   - Use C++20 `requires` clauses and standard/custom concepts to constrain template parameters instead of legacy SFINAE or `std::enable_if_t`.
   - Constrain the `AlignedAllocator` and mathematical expression templates to only accept compatible numeric types or classes satisfying specific concept interfaces (e.g. `TensorExpression`).

3. **`std::jthread` & Cooperative Threading**:
   - Use `std::jthread` in `ThreadPool` instead of `std::thread`. `std::jthread` automatically signals cooperative cancellation via `std::stop_token` and auto-joins on destruction, avoiding resource leaks.
   - Leverage C++20 thread synchronization primitives such as `std::barrier`, `std::latch`, or `atomic::wait` to coordinate worker threads without heavy mutex synchronization.

4. **`std::format` (Structured Formatting)**:
   - Use `std::format` (from `<format>`) for all logging, training progress output, and error reporting, avoiding verbose stream insertions and unsafe `printf` formatting.

---

## Project Structure & Architecture

```text
CS200-Cpp/                           # Git root
├── AGENTS.md                        # Agent instructions (this file)
├── implementation_plan.md           # Architecture decisions & approved plan
├── TASKS.md                         # Phase-based task checklist
├── README.md                        # Project documentation
├── prompts.md                       # AI prompt tracking
├── CMakeLists.txt                   # CMake build configuration
├── .gitignore
├── logs/
│   └── agent_history.log            # Agent interaction log
│
├── include/nn/                      # ── HEADER FILES (.hpp) ──
│   ├── Core/                        # Infrastructure
│   │   ├── AlignedAllocator.hpp     # Cache-aligned memory (128B for M1)
│   │   ├── ThreadPool.hpp           # Singleton work-stealing pool
│   │   └── Device.hpp               # CPU/Metal device selector (Abstract Factory)
│   │
│   ├── Compute/                     # Compute backends (Strategy pattern)
│   │   ├── Backend.hpp              # Abstract interface
│   │   ├── CPUBackend.hpp           # NEON SIMD + ThreadPool
│   │   └── MetalBackend.hpp         # GPU compute (PIMPL for ObjC)
│   │
│   ├── Tensor/                      # Tensor system
│   │   ├── Storage.hpp              # Shared storage (Flyweight)
│   │   ├── Expression.hpp           # Expression templates (Proxy)
│   │   ├── Tensor.hpp               # N-dim tensor (CRTP base)
│   │   ├── Matrix.hpp               # 2D specialization
│   │   └── Vector.hpp               # 1D specialization
│   │
│   ├── Autograd/                    # Computational graph
│   │   ├── GradFn.hpp               # Abstract gradient function node
│   │   ├── ArithmeticOps.hpp        # AddBackward, SubBackward, MulBackward
│   │   ├── MatMulBackward.hpp       # Matrix multiply backward
│   │   └── ActivationOps.hpp        # ReLU, Sigmoid, Tanh backward
│   │
│   ├── Layers/                      # Neural network layers
│   │   ├── Layer.hpp                # Abstract (Template Method)
│   │   ├── Linear.hpp               # Fully-connected
│   │   ├── Activation.hpp           # ReLU, Sigmoid, Tanh (Factory Method)
│   │   ├── Dropout.hpp              # Regularization
│   │   └── BatchNorm.hpp            # Batch normalization
│   │
│   ├── Optim/                       # Optimizers
│   │   ├── Optimizer.hpp            # Abstract base
│   │   ├── SGD.hpp                  # SGD + momentum
│   │   └── Adam.hpp                 # Adaptive moment estimation
│   │
│   ├── Loss/                        # Loss functions
│   │   ├── Loss.hpp                 # Abstract base
│   │   ├── MSELoss.hpp              # Mean squared error
│   │   └── CrossEntropyLoss.hpp     # Classification loss
│   │
│   ├── Model/                       # Model containers
│   │   ├── Sequential.hpp           # Chain of Responsibility
│   │   └── SequentialBuilder.hpp    # Builder pattern
│   │
│   ├── Data/                        # Data utilities
│   │   ├── DataSample.hpp           # (features, label) pair
│   │   └── DataLoader.hpp           # Iterator + batching + shuffle
│   │
│   └── Training/                    # Training infrastructure
│       ├── Callback.hpp             # Observer pattern
│       └── Checkpoint.hpp           # Memento pattern
│
├── src/                             # ── SOURCE FILES (.cpp) ──
│   ├── main.cpp                     # Training demo entry point
│   ├── Core/
│   │   ├── ThreadPool.cpp
│   │   └── Device.cpp
│   ├── Compute/
│   │   ├── CPUBackend.cpp           # NEON SIMD implementation
│   │   ├── MetalBackend.mm          # Objective-C++ Metal bridge
│   │   └── matmul.metal             # GPU compute shader
│   ├── Tensor/
│   │   ├── Storage.cpp
│   │   ├── Tensor.cpp
│   │   ├── Matrix.cpp
│   │   └── Vector.cpp
│   ├── Autograd/
│   │   ├── GradFn.cpp
│   │   ├── ArithmeticOps.cpp
│   │   ├── MatMulBackward.cpp
│   │   └── ActivationOps.cpp
│   ├── Layers/
│   │   ├── Linear.cpp
│   │   ├── Activation.cpp
│   │   ├── Dropout.cpp
│   │   └── BatchNorm.cpp
│   ├── Optim/
│   │   ├── SGD.cpp
│   │   └── Adam.cpp
│   ├── Loss/
│   │   ├── MSELoss.cpp
│   │   └── CrossEntropyLoss.cpp
│   ├── Model/
│   │   └── Sequential.cpp
│   ├── Data/
│   │   └── DataLoader.cpp
│   └── Training/
│       ├── Callback.cpp
│       └── Checkpoint.cpp
│
└── build/                           # CMake build directory (gitignored)
```

---

## Key Modules — When to Modify What

| If you need to... | Modify / Create |
| :--- | :--- |
| **Change tensor storage or memory alignment** | `AlignedAllocator.hpp`, `Storage.hpp` |
| **Add SIMD optimizations** | `CPUBackend.cpp` (add NEON intrinsics) |
| **Add GPU operations** | `MetalBackend.mm` + `.metal` shader files |
| **Add matrix operations (matmul, transpose)** | `Matrix.hpp/.cpp` + `Backend::matmul()` |
| **Add a new autograd operation** | New `GradFn` subclass in `Autograd/` |
| **Add a new layer type** | Subclass `Layer` in `Layers/` |
| **Add a new activation function** | Factory method in `Activation.hpp` |
| **Add a new optimizer** | Subclass `Optimizer` in `Optim/` |
| **Add a new loss function** | Subclass `Loss` in `Loss/` |
| **Change forward/backward pass** | `Sequential.hpp/.cpp` or individual Layer subclasses |
| **Add training hooks (logging, early stop)** | Subclass `TrainingCallback` in `Training/` |
| **Save/load model weights** | `Checkpoint.hpp/.cpp` |
| **Load real data (CSV, MNIST)** | Extend `DataLoader` in `Data/` |

---

## Coding Conventions

### File Naming
- Headers: `include/nn/Module/ClassName.hpp`
- Sources: `src/Module/ClassName.cpp`
- Metal sources: `src/Compute/*.metal`
- Objective-C++ bridges: `src/Compute/*.mm`
- One class per file (header + source pair)

### Code Style
```cpp
// Use #pragma once for header guards
#pragma once

// Include order: std → Apple frameworks → project headers
#include <vector>
#include <functional>
#include <cmath>
#include <arm_neon.h>          // NEON SIMD (ARM64)
#include "nn/Tensor/Tensor.hpp"

// Namespace: nn (all library code)
namespace nn {

// Naming: PascalCase for classes, camelCase for methods, snake_case_ for private members
// Private member suffix: trailing underscore (data_, shape_, strides_)
// Smart pointers: std::unique_ptr for ownership, std::shared_ptr for shared Storage
// Virtual destructors on ALL base classes
// Dtype: float (32-bit) everywhere — NEVER use double for tensor data

class MyClass {
public:
    explicit MyClass(int size);
    virtual ~MyClass() = default;

    int rank() const;
    int size() const;

private:
    std::vector<float, AlignedAllocator<float>> data_;
    std::vector<int> shape_;
};

} // namespace nn
```

### Operator Conventions
```cpp
// Follow PyTorch convention (NOT the C# project's % for matmul):
//   operator+  → element-wise addition
//   operator-  → element-wise subtraction
//   operator*  → element-wise multiplication (Hadamard product)
//   operator/  → element-wise division
//   matmul()   → matrix multiplication (named function)
//   operator*  → scalar multiplication (when one operand is float)
//   operator() → N-dim indexing (Tensor)
//   operator[] → 1D indexing (Vector)
```

---

## Design Patterns — 13 Total

| # | Pattern | Class(es) | Purpose |
|---|---------|-----------|---------|
| 1 | **Strategy** | `Backend` → `CPUBackend`, `MetalBackend` | Swap compute backends at runtime |
| 2 | **Abstract Factory** | `Device::createBackend()` | Device-specific object creation |
| 3 | **Template Method** | `Layer::forward()` / `backward()` | Layer lifecycle with overridable hooks |
| 4 | **Factory Method** | `Activation::ReLU()`, `::Sigmoid()`, `::Tanh()` | Named constructors for activations |
| 5 | **Chain of Responsibility** | `Sequential::forward()` | Each layer processes and passes to next |
| 6 | **Observer** | `TrainingCallback` subscriptions | Decouple training events from handlers |
| 7 | **Singleton** | `ThreadPool::instance()` | Global thread pool, one instance |
| 8 | **Builder** | `SequentialBuilder` | Fluent API for model construction |
| 9 | **Flyweight** | `Storage` shared via `shared_ptr` | Memory-efficient tensor views |
| 10 | **Memento** | `Checkpoint::save()`/`load()` | Model serialization / state restore |
| 11 | **CRTP** | `TensorBase<Derived>` | Static polymorphism in hot paths |
| 12 | **Proxy** | Expression templates (`AddExpr`) | Lazy eval, eliminate temporaries |
| 13 | **Iterator** | `DataLoader::begin()`/`end()` | Range-based for loop over batches |

---

## Common Pitfalls & Anti-Patterns

> [!WARNING]
> **OBJECT SLICING**
> When storing `Layer` objects in `std::vector`, use `std::vector<std::unique_ptr<Layer>>` to prevent slicing. Never store polymorphic objects by value in containers.

> [!WARNING]
> **ENFORCE SOLID PRINCIPLES**
> - **Single Responsibility**: Tensor handles storage/indexing, Backend handles math, Layer handles forward/backward, Optimizer handles parameter updates.
> - **Open/Closed**: Add new layers by subclassing `Layer`, not by modifying `Sequential` with switch statements.
> - **Liskov Substitution**: `Matrix` and `Vector` must be usable wherever `Tensor` is expected.

> [!IMPORTANT]
> **MEMORY MANAGEMENT**
> Use `std::vector` with `AlignedAllocator` for tensor data (not raw `new[]`). Use `std::unique_ptr<Layer>` for polymorphic ownership. Use `std::shared_ptr<Storage>` for view semantics. Mark base class destructors `virtual`.

> [!CAUTION]
> **TENSOR VIEW SEMANTICS**
> Views (reshape, view, rowView, colView) share `Storage` via `shared_ptr`. Views must NOT outlive their parent Storage — but `shared_ptr` ref counting handles this automatically. `clone()` creates independent data.

> [!CAUTION]
> **NEVER USE DOUBLE FOR TENSOR DATA**
> All tensor storage uses `float` (32-bit). This was benchmarked: float is 2× faster on M1 NEON (matmul: 10.7ms vs 22.3ms for 512², elementwise: 1.86× speedup). Metal GPU has limited double support.

> [!NOTE]
> **C# → C++ TRAPS TO AVOID**
> - C# `double` → C++ `float` (performance decision, NOT the same as C# original)
> - C# `Array.Clone()` → C++ `std::vector` copy is already deep
> - C# `params int[]` → `std::initializer_list<int>` or variadic templates
> - C# properties → do NOT create trivial getters/setters
> - C# `Random` → use `<random>` with `std::mt19937`. Do NOT use `rand()`
> - C# `%` for matmul → C++ `matmul()` named function

> [!NOTE]
> **AUTOMATIC LOG ENTRY FORMAT**
> Every time you finish a task, append to `logs/agent_history.log` in this format:
> ```text
> [YYYY-MM-DD HH:MM:SS] Task: <task_id> <task_name>
> Prompt: <brief prompt summary>
> Files Modified: <list of files>
> Summary of Changes: <brief bulleted list>
> ---
> ```

---

## Reference: C# Source Files (Read-Only Reference)

The original C# implementation is at `/Users/huynguyen/Projects/Perceptron/Perceptron/`. Key files for porting reference:

| C# File | C++ Target | Notes |
| :--- | :--- | :--- |
| `Tensor/Tensor.cs` (270 lines) | `Tensor.hpp/.cpp` | Core: shape, strides, offset, flat storage, elementwise ops. **Change double→float.** |
| `Tensor/Matrix.cs` (253 lines) | `Matrix.hpp/.cpp` | 2D: row/column views, transpose, matmul. **Replace % with matmul().** |
| `Tensor/Vector.cs` (142 lines) | `Vector.hpp/.cpp` | 1D: dot product, scale, swap. **Add NEON acceleration.** |
| `Layer.cs` (17 lines) | `Layer.hpp` | Abstract: forward, backward, getParameters. **Add Template Method hooks.** |
| `Linear.cs` (79 lines) | `Linear.hpp/.cpp` | FC layer: weights, bias, Xavier init. **Use mt19937, not Random.** |
| `Activation.cs` (46 lines) | `Activation.hpp/.cpp` | ReLU, Sigmoid, Tanh. **Add LeakyReLU, Softmax.** |
| `NeuralNetwork.cs` (51 lines) | `Sequential.hpp/.cpp` | Layer container. **Rename to Sequential, add unique_ptr.** |
| `SGD.cs` (25 lines) | `SGD.hpp/.cpp` | param -= lr * grad. **Add momentum, add Optimizer base.** |
| `DataSample.cs` (129 lines) | `DataSample.hpp` + `DataLoader.hpp/.cpp` | **Split into DataSample + DataLoader. Add Iterator.** |
| `Program.cs` (50 lines) | `main.cpp` | Training loop demo. **Add benchmarks, pattern demos.** |

---

## Educational & Communication Rules

> [!IMPORTANT]
> **EDUCATIONAL CONTEXT DIRECTIVE**
> This project is for learning and architectural exploration. When creating new foundational classes, starting a new phase, or implementing major architectural components, you MUST:
> 1. **Explain the Architecture**: Provide a clear explanation in the chat of what the new classes are for, their roles, and how they will be implemented (including any specific patterns or technologies used).
> 2. **Compare with C#**: Explicitly compare the new C++ approach to the former C# `Perceptron` project. Explain why the C++ approach is different (e.g., manual memory management, pointer semantics, CPU cache alignment, execution speed).
> 3. Provide this context directly in the **chat response** for the user to read, rather than modifying documentation files unless explicitly asked.
