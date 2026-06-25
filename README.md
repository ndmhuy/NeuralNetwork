# CS200 — C++ Deep Learning Library (from scratch)

A high-performance, from-scratch C++17 Deep Learning library imitating PyTorch, ported and expanded from a prior C# NeuralNetwork project.

## Features

- **Tensor System**: N-dimensional tensors with shared storage, views, reshape, and expression templates for lazy evaluation
- **Autograd Engine**: Dynamic computational graph with automatic differentiation (define-by-run, like PyTorch)
- **Neural Network Layers**: Linear, Activation (ReLU, Sigmoid, Tanh, LeakyReLU, Softmax), Dropout, BatchNorm
- **Optimizers**: SGD (with momentum), Adam
- **Loss Functions**: MSE, CrossEntropy
- **Performance**: ARM NEON SIMD (4 floats/instruction), cache-aligned allocator, tiled matmul, thread pool parallelism
- **GPU Acceleration**: Optional Apple Metal backend for M1 (unified memory, zero-copy)
- **13 Design Patterns**: Strategy, Abstract Factory, Template Method, Factory Method, Chain of Responsibility, Observer, Singleton, Builder, Flyweight, Memento, CRTP, Proxy, Iterator

## Build

```bash
mkdir build && cd build && cmake .. && make
./nn_demo
```

## Requirements

- C++17 compiler (Apple Clang 21+)
- CMake ≥ 3.16
- macOS with ARM64 (Apple Silicon) for NEON SIMD
- Xcode Metal Toolchain (optional, for GPU acceleration)

## Architecture

```
Infrastructure    → AlignedAllocator, ThreadPool, Device
Compute Backend   → Backend (abstract) → CPUBackend (NEON), MetalBackend (GPU)
Autograd          → GradFn → AddBackward, MatMulBackward, ActivationBackward
Tensor Core       → Storage, Tensor, Matrix, Vector, Expression Templates
Neural Network    → Layer → Linear, Activation, Dropout, BatchNorm
Model             → Sequential (Chain of Responsibility), SequentialBuilder (Builder)
Optimizers        → Optimizer → SGD, Adam
Loss              → Loss → MSELoss, CrossEntropyLoss
Data              → DataSample, DataLoader (Iterator)
Training          → TrainingCallback (Observer), Checkpoint (Memento)
```

## AI Usage Declaration

This project uses AI assistance for code generation. All prompts are documented in `prompts.md`.
