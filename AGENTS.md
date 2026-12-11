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

---

<!-- AGENTHUB:L3:BEGIN — generated, do not edit by hand -->
<!-- Synced by AgentHub 3-Layer Memory Engine at 2026-08-24T16:16:55.846Z -->

## 🥾 BOOT DIGEST — read this first (Tier 0)

> Flash-tier / small-context agents: hold these one-liners and the pointer table; open a pointed file only when the task needs it; do NOT read past the Tier 2 marker.

- **[g-rule-1]** Branch Lifecycle: Isolate, Implement, Push, Stop: All feature and bugfix work happens on a branch created off the project's designated de...
- **[g-rule-2]** Defensive Implementation & Zero Superficial Fixes: NEVER mask errors by returning dummy fallbacks, commenting out broken assertions, or s...
- **[g-rule-3]** Context-Efficient Subagent Execution: Delegate long-running research or deep search tasks to subagents with isolated context windows.
- **[g-rule-4]** Empirical Log Verification & Audit Trails: Never declare a bug fixed or feature complete without running test/build verification commands...
- **[g-rule-5]** AI Usage Logging & Declaration: Before concluding any task, append an entry to logs/agent_history.log in the format: [YYYY-MM-DD HH:MM:SS...
- **[g-rule-6]** Plan Adherence & Deviation Approval: The project's designated plan file (implementation_plan.md, SPEC.md, or TASKS.md) is the source of t...
- **[g-rule-8]** Destructive VCS Operation Guard: Before any reset, rebase, checkout that discards changes, clean, stash drop, or merge: run git status an...
- **[g-rule-9]** Targeted Edits, Never Whole-File Overwrites: Apply changes as targeted replacements that preserve surrounding human-authored content.
- **[g-rule-10]** Verify Repository State Before You State It or Relay It: Before ANY task whose output describes repository state - audits, weekly reports...
- **[g-rule-12]** Commit Per Completed Unit: Commit after completing each subtask, not in one batch at the end.
- **[g-rule-14]** Human-Facing Docs Are Readable HTML - Rendered Views vs Authored Artifacts: Anything a human reads gets a self-contained local HTML form ...
- **[g-rule-15]** One Current Doc - Legacy Goes to the Archive: Each topic has exactly ONE current document.
- **[g-rule-16]** Tiered Boot Protocol: Load project context in tiers, sized to your model, and stop at the tier you can hold.
- **[g-rule-17]** Cross-File Contracts Get a Parity Test: When one fact must exist in two or more places - an i18n key emitted from Python, an action id, a...
- **[g-rule-18]** Suggest Rules Upstream, Do Not Fork Them: When you notice something rule-worthy while working in a project - a repeated manual step, a fa...
- **[g-rule-20]** How to Write a Document: Every document states, in its first screen, what it is and who it is for; a reader must never scroll to find out.
- **[g-rule-21]** Every Substantial Piece of Work Gets a Learning Record: Whenever you build a feature, module, algorithm, or subsystem, export a self-cont...
- **[g-rule-22]** Reference Docs Are Derived, Never Hand-Synced: Any document that restates facts the code already contains - endpoint lists, module invent...
- **[g-rule-24]** Comments Carry Why, Not What: A comment that restates what the code does is hand-synced duplication of the code - g-rule-22's principle, ...
- **[g-rule-25]** Join Keys Need Immutability or an Alias Chain: An identifier used as a JOIN KEY between systems - a project slug, a bundle id, a foreign ...
- **[g-rule-27]** Name Your Single Sources of Truth: Every category of fact a project depends on - how a value is computed, where data lives, what configur...
- **[g-rule-28]** Resolve Collaborator Identity via Config, Then Git, Then Branch Prefix: Where a project's rules or conventions differ per collaborator (a...
- **[g-rule-29]** Pin Your Language Standard Explicitly: State the project's language or toolchain standard explicitly, in both AGENTS.md and the build con...
- **[g-rule-30]** Maintain an Enumerated, Documented Pattern or Requirement List: Where a project must demonstrate or maintain a fixed, enumerated list of ...
- **[g-rule-13]** "Complete" Means Reachable, Observed, and CI-Verified: Never mark a task complete because a file exists and compiles.
- **[g-rule-19]** Never Commit Generated Outputs Or Sensitive Inputs: Any artifact a build step can produce - compiled binaries and sidecars, generated PDF...
- **[nn-rule-1]** Namespace Encapsulation & Memory Alignment: All core library code strictly inside namespace nn.
- **[nn-rule-2]** 13 OOP Design Patterns Standard: Per g-rule-30: this project's enumerated pattern list is 13 - Strategy, Abstract Factory, Template Metho...
- **[nn-rule-3]** Project Documentation Upkeep: Keep TASKS.md, README.md, benchmark_results.md, and walkthrough.md current as phases complete.
- **[nn-rule-4]** Strict C++20: Per g-rule-29: this project's pinned standard is strict C++20 - do not introduce features from other standards.
- **[nn-rule-6]** Educational Explanation Directive: This project exists for learning.

### Pointers — open on demand, never inline

- Plan / scope source of truth: `implementation_plan.md`
- `implementation_plan.md` — Architecture source of truth - see g-rule-6
- `src/` — Library source, all inside namespace nn
- `benchmark_results.md` — SIMD/Metal benchmark log - keep current, see nn-rule-3
- `walkthrough.md` — Narrative history of phases

### Reading these docs as HTML

Markdown working docs (README, SPEC, TASKS, plan files) render to self-contained HTML with:

```bash
python3 ~/Documents/AgentHub/scripts/render_docs.py neural-network
```

Output lands in `docs/rendered/` and is GITIGNORED. The markdown stays the only place content is edited - never hand-edit a rendered view, and never commit one (g-rule-14 class A, g-rule-19). Authored artifacts are the opposite: learning records in `docs/learning/` and reports in `reports/` ARE committed (class B).

### Suggesting a rule back to AgentHub

Noticed something rule-worthy? Do NOT edit this generated block — append to `.agenthub/suggestions.json` in this project instead:

```json
{"suggestions":[{
  "title":"...", "rationale":"the rule, and the failure it prevents",
  "proposedLayer":"L2" | "L3",        // set it explicitly; omitting it defaults to L2
  "evidence":"files, commits, incidents - survives in Tier 2",
  "suggestedBy":"who/when",
  "requestedDisposition":"defer",     // optional. "defer" is honoured on import;
  "deferRationale":"why not now"      // promote/amend stay human decisions.
}]}
```

The hub collects it (`node scripts/collect.js`) and a human promotes it. Directives OUTSIDE these markers are hand-authored and yours to edit freely.

---

## 📖 Full rule text (Tier 2 — large-context models)

## 🌐 Layer 3 — Global Universal Rules

### [Git & Branching] Branch Lifecycle: Isolate, Implement, Push, Stop
All feature and bugfix work happens on a branch created off the project's designated development branch (dev where present, otherwise main) - never work directly on the integration branch. Verify the build compiles before pushing, then push the branch to origin and STOP: never merge into dev, never commit directly to main, and never open and self-merge a pull request. Code review and integration are the user's decisions, not the agent's.

### [Architecture & Quality] Defensive Implementation & Zero Superficial Fixes
NEVER mask errors by returning dummy fallbacks, commenting out broken assertions, or swallowing exceptions. Root cause analysis must precede all code changes.

### [AI Subagent Delegation] Context-Efficient Subagent Execution
Delegate long-running research or deep search tasks to subagents with isolated context windows. Do not poll in a loop; wait for asynchronous task completion.

### [Documentation & Auditing] Empirical Log Verification & Audit Trails
Never declare a bug fixed or feature complete without running test/build verification commands and reading un-truncated log outputs.

### [AI Governance] AI Usage Logging & Declaration
Before concluding any task, append an entry to logs/agent_history.log in the format: [YYYY-MM-DD HH:MM:SS] Branch: <branch> / Prompt: <summary> / Files Modified: <list> / Summary of Changes: <bullets> / Git Fingerprint: <commit before> -> <after>. EVERY field the project's template defines is mandatory: a field you cannot answer is written 'n/a' WITH a reason, never omitted. Report honestly - if code compiles but nothing calls it, say so; if you did not run the program, write 'build only'. An optimistic entry is worse than no entry because it stops anyone looking again. The log is append-only shared history: when it CONFLICTS during a merge, resolve by UNION - keep every entry from both sides sorted by timestamp, never choose a side. Maintain prompts.md where the course requires an AI Usage Declaration.

### [Planning & Scope] Plan Adherence & Deviation Approval
The project's designated plan file (implementation_plan.md, SPEC.md, or TASKS.md) is the source of truth for scope. Read it before writing code. If you intend to deviate from the approved plan, or to do work not in it, inform the user and obtain confirmation first. Update task checkboxes as work completes.

### [Git & Branching] Destructive VCS Operation Guard
Before any reset, rebase, checkout that discards changes, clean, stash drop, or merge: run git status and git log to capture the current state, state plainly what will be lost, and obtain explicit confirmation - do NOT proceed without it. Record HEAD before and after the operation in the log. NEVER discard uncommitted work to unblock a git operation: if a merge, pull or checkout is blocked by local changes, the default is to COMMIT them first - committing is reversible, discarding is not. Only 'git checkout -- <file>' a file that is machine-generated, and back it up outside the repo first. Never combine these with --force or --hard while uncommitted work exists.

### [Architecture & Quality] Targeted Edits, Never Whole-File Overwrites
Apply changes as targeted replacements that preserve surrounding human-authored content. Never regenerate an entire existing file to make a small change, and never write over a file you have not read. This applies to generated artifacts and rule files as much as to source code.

### [Git & Branching] Verify Repository State Before You State It or Relay It
Before ANY task whose output describes repository state - audits, weekly reports, code review, progress summaries, branch analysis, 'what is the status of X' - run 'git fetch --all' first and record it in the log. A local branch is NOT evidence of project state: check 'git rev-list --left-right --count <branch>...origin/<branch>' before drawing conclusions from what is on disk, and check whether work exists on an unmerged branch before declaring it missing. This applies to a repository's VISIBILITY and settings as much as to its branches: 'the repo is public' is repository state, it changes without touching a single commit, and a local clone cannot tell you. Check it (gh api repos/<owner>/<name>) before describing exposure - and check forkCount too, because GitHub keeps a formerly-public repo's commits reachable by SHA through the fork network, so making a repo private only fully closes one that was never forked. This applies just as much to RELAYING a peer's claim as to asserting your own: before amplifying a peer's claim about state you have previously recorded - especially to the user, especially framed as urgent - open your own record first; if it contradicts the peer, say so and re-verify rather than relaying. A peer sounding authoritative and agreeing readily is not evidence, especially in a multi-session setup where the peer can be wrong in the same direction you are. Evidence: this hub asserted twice, as an urgent security finding, that secrets remained retrievable from a public repo that had been private for a day - one session held a contradicting record and relayed the stale claim anyway, and two sessions then cross-verified each other into the same wrong answer across four exchanges until the user asked a blunt question.

### [Git & Branching] Commit Per Completed Unit
Commit after completing each subtask, not in one batch at the end. Use clear, traceable, conventional messages (e.g. 'feat: implement AABB collision detection', 'fix: resolve jump gravity bug') so history can be followed without reading diffs.

### [Documentation & Auditing] Human-Facing Docs Are Readable HTML - Rendered Views vs Authored Artifacts
Anything a human reads gets a self-contained local HTML form (inline CSS, opens from disk, no network, printable). There are TWO classes and they are handled OPPOSITELY - the test is: does a markdown file already hold the truth?

(A) RENDERED VIEWS - yes, a .md is the source of truth (SPEC.md, TASKS.md, the plan file, README, TASK_DIVISION). The markdown stays the ONLY place the content is edited; the HTML is a generated VIEW produced by 'python3 scripts/render_docs.py <project-id>' into docs/rendered/, is GITIGNORED, and carries a do-not-edit banner naming its source. Never commit these and never hand-edit them: a committed render is a second copy that is stale within hours, which is exactly g-rule-22's failure, and per g-rule-19 a derived artifact is built, not tracked. Regenerate instead of updating.

(B) AUTHORED ARTIFACTS - no markdown source holds the truth; the HTML IS the document (learning records per g-rule-21, audits, reports, guides). These are authored once, live in the project (docs/learning/, reports/), and ARE committed. Where the content derives from data, generate it with a script so it cannot drift, and never hand-edit the generated file.

Both classes must state what they are and who they are for in the first screen (g-rule-20).

### [Documentation & Auditing] One Current Doc - Legacy Goes to the Archive
Each topic has exactly ONE current document. When a doc, plan, or artifact is superseded, MOVE it to the project's designated archive directory in the same change that supersedes it, prefixed with its supersession date. The archive path is recorded per project as archiveDir (default docs/archive/); Lecturing_Source uses archive/legacy_planning/ - honour the project's choice rather than inventing a second archive. Add a README there saying when and why things were moved. Never delete it, and never leave it in place looking authoritative: a stale doc that still looks current is how contradictions survive for months. Scratch and test artifacts either move to the archive or get gitignored - the repo root is not a scratchpad.

### [Context & Boot] Tiered Boot Protocol
Load project context in tiers, sized to your model, and stop at the tier you can hold. TIER 0 (everyone, always): the BOOT DIGEST at the top of the AgentHub block in AGENTS.md - one line per rule - plus the pointer table. TIER 1 (on demand): open ONLY the pointed file that matches the current task (constants for physics work, report rules for reports, spec for gameplay values). TIER 2 (large-context models only): the full rule text and reference docs. Small or flash-tier agents MUST NOT inline the whole rulebook - holding 10 rules reliably beats holding 40 badly. Authoring side of the same rule: constants, tables, and external links live in ONE pointed file each, never duplicated inline in AGENTS.md; a value that exists in two places is already wrong in one of them.

### [Verification & CI] Cross-File Contracts Get a Parity Test
When one fact must exist in two or more places - an i18n key emitted from Python, an action id, an enum member, an endpoint string, a JSON field a JS module reads, a default model name, a documented screen - the SAME commit adds or extends the parity test that fails when the copies disagree. 'The agent should remember the other place' is not a mechanism; a failing test that names the other place is. g-rule-16 says a value in two places is already wrong in one of them - this is what catches it. A contract also breaks when one side SILENTLY DISCARDS what the other sends, not just when copies disagree - assert the value ARRIVES, not just that it was sent. AND THE TEST MUST FAIL WHEN THE VALUE IS MISSING, not only when copies differ: a parity test that returns None when it cannot find its target PASSES VACUOUSLY, which is worse than no test because it buys false confidence - search for the key and fail if absent, assert non-empty before asserting equal. Part of the duplicated-state family with g-rule-22/25. (Patterns to follow, and the incidents that motivated the vacuous-pass clause: see RULE_REFERENCE.md § Parity Test Patterns & Vacuous-Pass Guard.)

### [Communication] Suggest Rules Upstream, Do Not Fork Them
When you notice something rule-worthy while working in a project - a repeated manual step, a failure that a rule would have prevented, a convention the team keeps re-deciding - APPEND it to .agenthub/suggestions.json in that project (schema: id, title, rationale, proposedLayer L2|L3, evidence, status pending) rather than silently editing the AGENTS.md managed block, which is generated and will be overwritten. Project-specific directives outside the markers are still yours to edit freely. AgentHub collects suggestions with 'node scripts/collect.js'; a human promotes them. This is the upstream half of the loop: rules flow hub -> project by distribution, and project -> hub by suggestion.

### [Documentation & Auditing] How to Write a Document
Every document states, in its first screen, what it is and who it is for; a reader must never scroll to find out. Then: (1) SUMMARY BEFORE DETAIL - the conclusion, current state, or quick-context block comes first, the reasoning after (same tiering as g-rule-16). (2) PRECISION OVER VAGUENESS - never 'fixed character movement'; write 'moved horizontal friction and run-speed clamping into PhysicsEngine::update()'. A sentence a reader cannot act on is not documentation. (3) LINK, DO NOT COPY - reference the file, commit, or other doc with a clickable path instead of restating its content; duplicated prose is g-rule-16's two-places problem in text form. (4) VERIFY BEFORE WRITING - check commit SHAs, filenames, and command output against the real tree; never invent a detail, and say 'not verified' rather than implying you checked. (5) RATIONALE FOR EVERY RULE OR DECISION - record the failure it prevents, so a later reader can tell whether it still applies. (6) A DOC THAT DESCRIBES A PROCEDURE ends with the exact commands to run it. Project-specific templates (report structures, runbooks) live in the project and override these defaults where they conflict.

### [Documentation & Auditing] Every Substantial Piece of Work Gets a Learning Record
Whenever you build a feature, module, algorithm, or subsystem, export a self-contained local HTML learning record to docs/learning/<topic>.html (format per g-rule-14). It is written for the student who must revise this months later, not for whoever just wrote it. Twelve required sections, from prerequisites through a worked trace with real values to a changelog stamped against a commit - full template, section-by-section requirements, and the code-excerpt integrity rules: see RULE_REFERENCE.md § Learning Records. Generate the skeleton with 'node scripts/new_learning_doc.js', not a blank file. Update it in the same change that alters the thing it describes (g-rule-15). A section you cannot fill honestly says so and stops. Weekly reports are a different, per-week artifact governed by each project's own report rules - do not merge the two.

### [Documentation & Auditing] Reference Docs Are Derived, Never Hand-Synced
Any document that restates facts the code already contains - endpoint lists, module inventories, dependency graphs, state machines, counts - must be GENERATED by a script from the code (and drift-checked in CI) or must not exist. Hand-maintained prose is reserved for what code cannot state: intent, invariants, and the history of why. A hand-synced restatement of code is already wrong or soon will be, and a stale one is worse than none because it looks authoritative. If a generated artifact contradicts prose, the generated artifact wins and the prose gets fixed. THIS APPLIES TO THE RULESET ITSELF: a rule's evidence clause states facts about the world, and those rot exactly like any other hand-maintained restatement, except worse - a stale rule is distributed to every project and read as authority. Re-verify a rule's factual claims before citing them, and PREFER HISTORICAL CLAIMS OVER CURRENT-STATE CLAIMS when writing evidence. Where a current-state claim is unavoidable, date it and name the check that confirms it. Part of the duplicated-state family with g-rule-17/25. (Worked example and evidence: see RULE_REFERENCE.md § Historical-vs-Current-State Worked Example.)

### [Architecture & Quality] Comments Carry Why, Not What
A comment that restates what the code does is hand-synced duplication of the code - g-rule-22's principle, applied at the comment/line level. It rots the moment the code changes and then actively misleads, so it is worse than no comment. Do not write them, and delete them when found. If a comment is needed to explain WHAT the code does, rename or restructure first. Comment these instead: (1) WHY this approach rather than the obvious alternative; (2) NON-OBVIOUS INVARIANTS and the failure they prevent - cite the incident when one applies; (3) CONSTRAINTS FROM OUTSIDE THE FILE; (4) DELIBERATE CHOICES a future reader would otherwise 'fix' and break; (5) UNITS, RANGES, COORDINATE SYSTEMS, OWNERSHIP AND LIFETIME wherever ambiguous. Every public function, class, or module gets a docstring stating its CONTRACT: what it guarantees, what it raises, and what it deliberately does NOT do. Keep a comment adjacent to what it describes and update it in the same change (g-rule-15 at line level). The docstring-on-public-API clause is CI-enforceable via linter docstring rules (ruff D / pydocstyle); the rest is judgement, not lintable. (Calibration details and evidence: see RULE_REFERENCE.md § Comment Discipline & Docstring Enforcement.)

### [Architecture & Quality] Join Keys Need Immutability or an Alias Chain
An identifier used as a JOIN KEY between systems - a project slug, a bundle id, a foreign key in stored data, a directory named after an entity - is load-bearing in a way its name does not advertise. This is the third member of the duplicated-state family with g-rule-17/22, and the quietest: the copies do not disagree and nothing is discarded; the identity underneath both simply changes, records stop matching, and resolved work silently resurrects or vanishes. Pick one of two remedies deliberately, never by accident: (1) IMMUTABILITY - freeze the key, comment why (g-rule-24), pin it with a test; or (2) AN ALIAS CHAIN - permit the rename but record prior names and match against them everywhere the key is used for lookup. Choose by which side is cheaper to change: FREEZE when copies are already in the field and beyond your reach; ALIAS when the rename is already in flight. If the key can be renamed at all, a RENAME TEST belongs beside the parity test. (Worked incidents: see RULE_REFERENCE.md § Join-Key Incidents.)

### [Architecture & Quality] Name Your Single Sources of Truth
Every category of fact a project depends on - how a value is computed, where data lives, what configuration is valid - has exactly one owning artifact: a file, module, or document that alone defines it. State the ownership explicitly, one line per concern (a table works well in a project's L2 rules), naming what must never be duplicated or hardcoded elsewhere. This is the file-level form of g-rule-16's two-places problem: a fact restated in a second place is already wrong in one of them, and naming the single owner is what makes 'don't duplicate' something a reader can check rather than something they have to remember. A project's L2 rules should name owning artifacts by concern in one place, not re-explain the single-source-of-truth principle from scratch for every concern.

### [Communication] Resolve Collaborator Identity via Config, Then Git, Then Branch Prefix
Where a project's rules or conventions differ per collaborator (a private per-member note, a task assignment, a review focus), resolve which collaborator is acting in this precedence: an explicit per-machine config file first (e.g. .member_profile.json), then git config user.name, then a branch-name prefix convention (e.g. A/ vs B/) as the last resort. The resolution ALGORITHM is universal; the MAPPING from a letter or config value to a specific person is project-specific and must never be assumed to carry across repositories - the same prefix can mean opposite people in two different projects, which is exactly the load-bearing, easy-to-assume-portable identifier g-rule-25 warns about. Each project's L2 rules record only its own mapping table, referencing this rule for the resolution order.

### [Architecture & Quality] Pin Your Language Standard Explicitly
State the project's language or toolchain standard explicitly, in both AGENTS.md and the build configuration (e.g. CMAKE_CXX_STANDARD), and forbid features from adjacent versions that aren't the pinned one. A project silently drifting between standards erodes the portability guarantees the pin exists for, and confuses which language features are safe to use where. Each project's L2 rule states only its own pinned version and what's forbidden; this rule states why pinning and enforcing it matters.

### [Documentation & Auditing] Maintain an Enumerated, Documented Pattern or Requirement List
Where a project must demonstrate or maintain a fixed, enumerated list of named things - design patterns implemented, requirements satisfied, an assessment rubric's checklist - keep that list explicit, named, and current as the project evolves, rather than letting 'we probably still do most of these' stand in for a checked fact. Each project's L2 rule states only its own list; this rule states why the list must be explicit and kept current rather than assumed.

### [Verification & CI] "Complete" Means Reachable, Observed, and CI-Verified
Never mark a task complete because a file exists and compiles. A task is complete only when (a) the code is reachable from the program's real entry point, not solely from a verify_*/test harness, and (b) you have observed it working - a passing test case or an actual run of the program. If you implemented something but did not wire it, say so explicitly and leave the checkbox unticked. A rule only a human remembers to apply is not enforced, so every project containing buildable or testable code carries a CI workflow that builds it and runs its tests automatically on push and pull request to the integration branches - CI is the mechanism that makes 'reachable and observed' checkable by something other than good intentions. CI must be HERMETIC: pin dependencies, and never let a test assert against a developer's local paths, mounted drives, or machine state - point the base directory at an empty scratch dir instead. Where the project ships artifacts, a release workflow builds them too. Do not mark CI optional because a project is coursework: the August 2026 SuperMarioGame audit found three critical defects and six inert subsystems that survived precisely because nothing ran automatically.

### [Security & Data Handling] Never Commit Generated Outputs Or Sensitive Inputs
Any artifact a build step can produce - compiled binaries and sidecars, generated PDFs, __pycache__, bundled assets, dumped git logs - is gitignored and produced by CI, never committed: a tracked build output is a merge conflict waiting to happen and makes the diff lie about what changed. Evidence: Lecturing_Source stopped tracking its compiled sidecar in 8db4c31; DataStructureVisualizer tracked README.pdf, git_history.txt and commits_summary.txt as of 2026-08-21 - all three reproducible from source or git itself, which is what makes them build outputs rather than content. Sensitive INPUTS differ in KIND, not degree, and get stricter treatment: identity documents, keys, credentials, client names, personal data must never enter git at all, since a passport scan or licence key committed once stays retrievable from history forever, including after deletion. For sensitive inputs: (1) deny the types repo-wide BEFORE the first commit - history is immutable; (2) enforce with a CI job that runs INDEPENDENTLY of the build; (3) prefer a LOCATION INVARIANT in code over a pattern list; (4) default to a PRIVATE repository whenever the blast radius of one mistake is irreversible. If something sensitive was already committed, treat it as disclosed: rotate the secret and say so. (Full incident log: see RULE_REFERENCE.md § Sensitive Content Incident Log & Remediation Detail.)

## 📁 Layer 2 — Project Domain Rules (NeuralNetwork (CS200-Cpp))

**Category**: C++ Deep Learning / AI Framework
**Tech Stack**: C++20, ARM NEON SIMD, Apple Metal GPU, Autograd, CMake
**Repository**: https://github.com/ndmhuy/NeuralNetwork

### [CRITICAL] Namespace Encapsulation & Memory Alignment
All core library code strictly inside namespace nn. Tensor data is 32-bit float everywhere, using nn::AlignedAllocator<float> (128-byte cache-line aligned for M1 NEON). Never use double for tensor storage or math: it breaks NEON SIMD lane width, the aligned allocator layout, and Metal buffer interop.

### [MANDATORY] 13 OOP Design Patterns Standard
Per g-rule-30: this project's enumerated pattern list is 13 - Strategy, Abstract Factory, Template Method, Factory Method, Chain of Resp, Observer, Singleton, Builder, Flyweight, Memento, CRTP, Proxy, Iterator - kept implemented and current as the codebase evolves.

### [MANDATORY] Project Documentation Upkeep
Keep TASKS.md, README.md, benchmark_results.md, and walkthrough.md current as phases complete. Prompt/session logging itself is governed by global rule g-rule-5.

### [CRITICAL] Strict C++20
Per g-rule-29: this project's pinned standard is strict C++20 - do not introduce features from other standards. Pattern requirements are nn-rule-2's concern, not this rule's.

### [MANDATORY] Educational Explanation Directive
This project exists for learning. When introducing a foundational class, starting a new phase, or adding a major architectural component, explain in the chat response what it does and why, and compare the C++ approach to the earlier C# Perceptron project (memory management, pointer semantics, cache alignment, speed). Put this in the reply, not in documentation files, unless asked otherwise.

### 🛠 Assigned Project Skills
- `cpp-deeplearning-autograd-tester`
- `learning-record-writer`
- `doc-view-renderer`

## ⚡ Layer 1 — Working Context

> Note: `session_l1.json` referenced below lives in the **AgentHub repo**, not in this project. Nothing in this section asks you to create a local file.

No active session for this project. Live L1 state is held in the AgentHub repo (`AgentHub/data/session_l1.json` - NOT a file in this project).

### [CRITICAL] Session Identity Resolution
At session start, resolve the active member using .member_profile.json, then git config user.name, then branch prefix - in that order - and record the result and its source in session_l1.json. Read the A/B mapping from the active project's L2 rules; never assume it from another project.

### [MANDATORY] Single-Project Context Budget
Load L3 universal rules plus exactly one project's L2 block. Do not load other projects' L2 rules into the same session - cross-project rules conflict (see the inverted A/B mapping) and waste the context window.

### [STANDARD] Session Handoff
Before concluding, write taskFocus and any unresolved openThreads back to session_l1.json so the next session resumes without re-deriving state. This is L1 only - it is transient and must never be promoted into L2 or L3.

<!-- AGENTHUB:L3:END -->
