# CS200 — C++ Deep Learning Library (from scratch)

A high-performance, from-scratch C++20 Deep Learning library imitating PyTorch, ported and expanded from a prior [C# NeuralNetwork project](https://github.com/huynguyen/Perceptron).

## Current Status: Phase 1 Complete ✅

The library compiles and successfully trains a neural network to learn **y = x²** — matching the original C# demo. Training converges from MSE ~983 to ~2.1 in 90 epochs with predictions like x=5 → 24.52 (true: 25.00).

## Features (Implemented)

- **Tensor System**: N-dimensional tensors with shared storage (Flyweight), zero-copy views, reshape/view (PyTorch semantics), contiguous(), clone()
- **Compute Backend**: Abstract Backend → CPUBackend (scalar loops; Phase 2 adds NEON SIMD)
- **Neural Network Layers**: Linear (Xavier init), Activation (ReLU, Sigmoid, Tanh via Factory Method)
- **Model**: Sequential (Chain of Responsibility with unique_ptr<Layer>)
- **Optimizer**: SGD with optional momentum, zeroGrad
- **Data**: DataSample, DataLoader (shuffle, batching)
- **Memory**: 128-byte cache-line aligned allocator for M1

## Features (Planned)

- **Autograd Engine**: Dynamic computational graph with automatic differentiation
- **More Layers**: Dropout, BatchNorm
- **More Optimizers**: Adam
- **Loss Functions**: MSE, CrossEntropy
- **Performance**: ARM NEON SIMD, tiled matmul, thread pool parallelism
- **GPU Acceleration**: Optional Apple Metal backend for M1
- **Design Patterns**: 13 total (7 implemented, 6 planned for Phase 3)

## Build

```bash
mkdir build && cd build && cmake .. && make
./nn_demo
```

## Requirements

- C++20 compiler (Apple Clang 21+)
- CMake ≥ 3.16
- macOS with ARM64 (Apple Silicon) for NEON SIMD
- Xcode Metal Toolchain (optional, for GPU acceleration)

## Architecture

```
Infrastructure    → AlignedAllocator, ThreadPool*, Device*
Compute Backend   → Backend (abstract) → CPUBackend, MetalBackend*
Tensor Core       → Storage (Flyweight), Tensor, Matrix, Vector
Neural Network    → Layer (Template Method) → Linear, Activation (Factory Method)
Model             → Sequential (Chain of Responsibility)
Optimizers        → Optimizer (abstract) → SGD
Data              → DataSample, DataLoader
```
*Planned for later phases

## Training Demo Output

```
Training for up to 200 epochs...

  Epoch   1 | MSE Loss:   983.5247
  Epoch   5 | MSE Loss:   518.3275
  Epoch  20 | MSE Loss:   121.2793
  Epoch  50 | MSE Loss:     7.8404
  Epoch  90 | MSE Loss:     2.1092
  (Early stopping — loss plateau at epoch 90)

=== Prediction Test ===
       x      True y   Predicted     Error
------------------------------------------
   -5.00       25.00       25.10      0.10
    0.00        0.00       -0.36     -0.36
    5.00       25.00       24.52     -0.48
    7.00       49.00       48.53     -0.47
```

## Design Patterns

| # | Pattern | Implementation | Status |
|---|---------|---------------|--------|
| 1 | **Strategy** | `Backend` → `CPUBackend` | ✅ Phase 1 |
| 2 | **Abstract Factory** | `Device::createBackend()` | 🔲 Phase 3 |
| 3 | **Template Method** | `Layer::forward()`/`backward()` | ✅ Phase 1 |
| 4 | **Factory Method** | `Activation::ReLU()`, `::Sigmoid()`, `::Tanh()` | ✅ Phase 1 |
| 5 | **Chain of Responsibility** | `Sequential::forward()` | ✅ Phase 1 |
| 6 | **Observer** | `TrainingCallback` | 🔲 Phase 3 |
| 7 | **Singleton** | `CPUBackend::instance()` | ✅ Phase 1 |
| 8 | **Builder** | `SequentialBuilder` | 🔲 Phase 3 |
| 9 | **Flyweight** | `Storage` shared via `shared_ptr` | ✅ Phase 1 |
| 10 | **Memento** | `Checkpoint::save()`/`load()` | 🔲 Phase 3 |
| 11 | **CRTP** | `TensorBase<Derived>` | 🔲 Phase 2 |
| 12 | **Proxy** | Expression templates | 🔲 Phase 2 |
| 13 | **Iterator** | `DataLoader::begin()`/`end()` | 🔲 Phase 3 |

## AI Usage Declaration

This project uses AI assistance for code generation. All prompts are documented in `prompts.md`.
