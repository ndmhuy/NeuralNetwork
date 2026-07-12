# CS200 — C++ Deep Learning Library (from scratch)

A high-performance, from-scratch C++20 Deep Learning library imitating PyTorch, ported and expanded from a prior [C# NeuralNetwork project](https://github.com/huynguyen/Perceptron).

## Current Status: Phase 3, 3.5, 4, 9, 10, VAE & Diffusion Complete ✅

The library compiles and fully supports:
- **Phase 1**: Core C++ MLP training.
- **Phase 2**: ARM NEON SIMD optimizations, tiled cache-aligned matrix multiplication, custom thread pool, and fused expression templates (.lazy() math templates).
- **Phase 3 & 3.5**: Autograd engine with dynamic computational graph, custom leaf module backprop routing (Pytorch-style pure module architecture), Loss layers, Adam optimizer, checkpoints, callbacks, and iterators.
- **Phase 4**: Apple Metal GPU acceleration for zero-copy unified memory matrix math.
- **Phase 9**: Reinforcement Learning DQN agent solving matrix Gaussian elimination.
- **Phase 10**: Poker Deep CFR agent trained via self-play for Heads-Up Limit Texas Hold'em.
- **VAE Support**: Deep Variational Autoencoder on MNIST with BatchNorm, Dropout, Residual Blocks, print loggers, early stopping, and interactive CLI.
- **Conditional Diffusion (DDPM) Support**: Denoising Diffusion Probabilistic Model on MNIST with linear beta schedule, sinusoidal time embeddings, class embeddings, interactive training loop, step-by-step console denoising visualization, and custom digit sequence generation stitched into PNG.
- **ResNet Support**: Dynamic branch addition, autograd skip connection routing, and Residual Blocks.

## Features (Implemented)

- **Tensor System**: N-dimensional tensors with shared storage (Flyweight), zero-copy views, reshape/view (PyTorch semantics), contiguous(), clone(), lazy expression templates
- **Compute Backend**: Abstract Backend → CPUBackend (NEON SIMD, ThreadPool parallelFor) & MetalBackend (GPU matrix math)
- **Neural Network Layers**: Linear (Xavier init), Activation (ReLU, Sigmoid, Tanh, LeakyReLU, Softmax), Dropout, BatchNorm, ResidualBlock (identity and projection skip connections)
- **Model**: Sequential (Chain of Responsibility with unique_ptr<Module>)
- **Optimizer**: SGD with optional momentum, zeroGrad
- **Loss Functions**: Loss (abstract) → MSELoss, CrossEntropyLoss
- **Autograd Engine**: Computational graph with reverse topological sort and ExprBackward fused SIMD gradients
- **Memory**: 128-byte cache-line aligned allocator for M1
- **Device Support**: Device selector abstraction (CPU vs GPU Metal selector)

## Features (Planned)

- **More Optimizers**: Adam (Implemented ✅)
- **Convolutional Neural Networks (CNN)**: Spatial convs and pooling
- **Recurrent Neural Networks (RNN & LSTM)**: Sequence modeling and BPTT
- **Transformers**: Multi-head attention and LayerNorm
- **LLM Inference**: generative unrolling with KV-caching

## Build

```bash
mkdir build && cd build && cmake .. && make -j4
# Run standard deep learning training demo
./nn_demo
# Run reinforcement learning matrix elimination demo
./gaussian_rl_demo
# Run Poker DQN RL Texas Hold'em demo
./poker_rl_demo
# Run VAE MNIST demo
./vae_demo
# Run Conditional Diffusion MNIST demo
./generate_digits_demo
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
| 1 | **Strategy** | `Backend` → `CPUBackend`, `MetalBackend` | ✅ Phase 1 & 4 |
| 2 | **Abstract Factory** | `Device::createBackend()` | ✅ Phase 3 |
| 3 | **Template Method** | `Module::forward()`/`backward()` | ✅ Phase 1 & 3.5 |
| 4 | **Factory Method** | `Activation::ReLU()`, `::Sigmoid()`, `::Tanh()` | ✅ Phase 1 |
| 5 | **Chain of Responsibility** | `Sequential::forward()` | ✅ Phase 1 |
| 6 | **Observer** | `TrainingCallback` | ✅ Phase 3 |
| 7 | **Singleton** | `ThreadPool::instance()` | ✅ Phase 2 |
| 8 | **Builder** | `SequentialBuilder` | ✅ Phase 3 |
| 9 | **Flyweight** | `Storage` shared via `shared_ptr` | ✅ Phase 1 |
| 10 | **Memento** | `Checkpoint::save()`/`load()` | ✅ Phase 3 |
| 11 | **CRTP** | `TensorBase<Derived>` | ✅ Phase 2 |
| 12 | **Proxy** | Expression templates | ✅ Phase 2 |
| 13 | **Iterator** | `DataLoader::begin()`/`end()` | ✅ Phase 3 |

## AI Usage Declaration

This project uses AI assistance for code generation. All prompts are documented in `prompts.md`.
