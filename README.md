<h1 align="center">nn — a C++20 deep learning library, from scratch</h1>

<p align="center">
  <em>Tensors, autograd, NEON SIMD kernels and Metal GPU compute — no BLAS, no dependencies.</em>
</p>

<p align="center">
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-blue.svg">
  <img alt="platform" src="https://img.shields.io/badge/platform-macOS%20ARM64-lightgrey.svg">
  <img alt="build" src="https://img.shields.io/badge/build-CMake%20%E2%89%A5%203.16-brightgreen.svg">
  <img alt="deps" src="https://img.shields.io/badge/dependencies-none-success.svg">
  <img alt="tests" src="https://img.shields.io/badge/tests-passing-brightgreen.svg">
</p>

---

A PyTorch-shaped deep learning library written from first principles in C++20:
its own tensor type with zero-copy views, a dynamic-graph autograd engine,
hand-written ARM NEON kernels, and custom Metal compute shaders. Nothing is
delegated to BLAS or MPS — every kernel here is in this repository.

It trains real models. Included demos cover an MLP, a deep residual VAE on MNIST,
a conditional DDPM diffusion model, a DQN agent, and a Deep-CFR poker agent.

**Why it might interest you:** the [optimisation notes](docs/OPTIMIZATION_NOTES.md)
document the performance work as 13 lessons with measurements and derivations —
including the roofline model that predicted a kernel's throughput to within 2%,
and three optimisations that *failed* and why.

## Quick start

```bash
git clone <repo-url> && cd CS200-Cpp
mkdir build && cd build
cmake ..          # defaults to Release: -O3 -DNDEBUG -mcpu=native
make -j8
./nn_demo
```

> [!IMPORTANT]
> Build with optimisation. The NEON intrinsics and lazy expression templates are
> inline-or-nothing: an unoptimised build measures **9-14x slower**. A bare
> `cmake ..` now defaults to Release, so this is only a hazard if you pass
> `-DCMAKE_BUILD_TYPE=Debug` explicitly.

## A complete training loop

```cpp
#include "nn/Module/SequentialBuilder.hpp"
#include "nn/Module/Linear.hpp"
#include "nn/Module/Activation.hpp"
#include "nn/Loss/MSELoss.hpp"
#include "nn/Optim/SGD.hpp"

using namespace nn;

auto model = SequentialBuilder()
    .add<Linear>(784, 128)
    .add<BatchNorm>(128)
    .add(Activation::ReLU())
    .add<Dropout>(0.2f)
    .add<Linear>(128, 10)
    .add(Activation::Softmax())
    .build();

SGD      optimizer(0.003f);
MSELoss  criterion;
auto     params = model->parameters();

for (int epoch = 0; epoch < 100; ++epoch) {
    Tensor yHat = model->forward(X);       // builds the autograd graph
    Tensor loss = criterion(yHat, Y);      // forward(), NOT compute() — see below
    loss.backward();                       // reverse-mode autodiff
    optimizer.step(params);
    optimizer.zeroGrad(params);
}
```

Switch device with one line — every kernel has a CPU and a Metal path:

```cpp
Device::setActive(Device::cpu());     // ARM NEON + ThreadPool
Device::setActive(Device::metal());   // Metal compute shaders
```

📘 **[Full usage guide →](docs/USAGE.html)** — tensors, views, autograd, custom
modules, checkpoints, and the gotchas that cost real debugging time.

## Performance

Measured on an Apple M1 (4P+4E, 7-core GPU) against PyTorch 2.13.0. Full
methodology, and why each number is what it is, in
**[benchmark_results.md](benchmark_results.md)**.

### Where the optimisation work got to

| Benchmark | Before | After | Speedup |
|---|---:|---:|---:|
| matmul 1024³ (CPU) | 351.6 ms | **8.8–12.4 ms** | **~30–40x** |
| matmul 1024³ (GPU) | 22.3 ms | **6.0 ms** | **3.4x** |
| VAE training step | 169.3 ms | **~18.4 ms** | **~9x** |

### Versus PyTorch

| | This library | PyTorch | Ratio |
|---|---:|---:|---:|
| matmul 1024³ CPU | 8.8–12.4 ms | 2.9 ms | **0.24–0.33x** |
| VAE training step | ~18.4 ms | 7.0 ms | **~0.38x** |
| elementwise `a+b` (256 MB) | **36.7 GB/s** | 22.0 GB/s | **1.7x faster** |

PyTorch's CPU GEMM reaches 607–757 GFLOPS — *above* this chip's ~540 GFLOPS NEON
peak — because Accelerate dispatches to the **AMX matrix coprocessor**, which is
undocumented and unreachable from `arm_neon.h` on M1–M3. That puts a hard ceiling
of ~0.31x on any pure-NEON GEMM. At 0.24–0.33x, essentially all the remaining gap
is coprocessor access rather than code quality — and single-core throughput is
**82 GFLOPS against the P-core's 102 GFLOPS peak, or 80% of theoretical**.

On bandwidth-bound elementwise work, where both implementations hit the same
memory wall, this library is **1.7x faster** — PyTorch's per-op dispatch is pure
loss there.

> [!NOTE]
> This is a fanless M1 and it throttles: the same binary measured 8.84 ms and
> 14.37 ms for 1024³ minutes apart. Ranges are real spread, not rounding.

🚀 **[Optimisation roadmap →](docs/ROADMAP.html)** — what is left, which technique
each item needs, and the arithmetic showing what it is worth.

## Features

**Tensor system** — N-dimensional tensors, `shared_ptr` storage (Flyweight),
zero-copy views, PyTorch `reshape`/`view` semantics, `contiguous()`, `clone()`,
128-byte aligned allocation, `Tensor::empty()` for fill-free output buffers, and
lazy expression templates (`.lazy()`) that fuse elementwise chains.

**Autograd** — dynamic graph, reverse topological sort, shared `AutogradMeta`
across views, `NoGrad` scope guard, fused `ExprBackward` gradients.

**Layers** — `Linear` (Xavier), `BatchNorm`, `Dropout`, `ResidualBlock`
(identity + projection), and `Activation`: ReLU, Sigmoid, Tanh, Softmax,
LeakyReLU, GELU, SiLU.

**Optimisers** — SGD (+momentum), Adam, RMSProp, AdamW.

**Compute backends** — `CPUBackend` (NEON intrinsics, register-blocked GEMM,
work-aware ThreadPool) and `MetalBackend` (register-tiled compute shaders,
build-time embedded, pooled buffers).

**Training** — `DataLoader` with shuffling and iterators, `Checkpoint`
save/load (Memento), `TrainingCallback` observers, early stopping.

<details>
<summary><strong>Design patterns used (13)</strong></summary>

| Pattern | Implementation |
|---|---|
| Strategy | `Backend` → `CPUBackend`, `MetalBackend` |
| Abstract Factory | `Device::createBackend()` |
| Template Method | `Module::forward()` / `backward()` |
| Factory Method | `Activation::ReLU()`, `::GELU()`, … |
| Chain of Responsibility | `Sequential::forward()` |
| Observer | `TrainingCallback` |
| Singleton | `ThreadPool::instance()` |
| Builder | `SequentialBuilder` |
| Flyweight | `Storage` shared via `shared_ptr` |
| Memento | `Checkpoint::save()` / `load()` |
| CRTP | `TensorBase<Derived>` |
| Proxy | Expression templates (`.lazy()`) |
| Iterator | `DataLoader::begin()` / `end()` |

</details>

## Demos

```bash
./nn_demo                  # MLP regression, ASCII function plot
./vae_demo                 # deep residual VAE on MNIST
./generate_digits_demo      # conditional DDPM, denoising visualised in-console
./gaussian_rl_demo         # DQN solving Gaussian elimination
./poker_rl_demo            # Deep CFR, heads-up limit Hold'em
./nn_cpu_vs_gpu_bench      # the benchmark behind the tables above
./test_runner              # test suite
```

## Gotchas

Three things that fail *quietly*. The [usage guide](docs/USAGE.html) covers each
in full.

1. **`Loss::forward()` attaches the autograd node; `Loss::compute()` does not.**
   A loop built on `compute()` makes `backward()` a silent no-op — the model
   trains on nothing while every log line looks normal. Use `forward()` or
   `operator()`.
2. **Metal shaders are embedded at build time**, so the GPU path works from any
   working directory. Previously they were loaded via CWD-relative paths and
   silently fell back to CPU when run from elsewhere.
3. **`NN_ENABLE_METAL` defaults to 0 when undefined**, so the library compiles as
   a pure-C++ unit from the `.cpp` sources alone. See *Vendoring* below.

## Vendoring into another project

The Metal backend is optional and lives in a `.mm` translation unit, so a
`.cpp`-only build links cleanly with no patching and no Metal frameworks:

```bash
clang++ -std=c++20 -O3 -mcpu=native -Iinclude \
        $(find src -name '*.cpp' -not -name 'main.cpp') your_app.cpp
```

`Device::metal()` still resolves in that configuration — it warns once and
returns a CPU backend, reporting its name as `Metal(CPU fallback)` so the
substitution is visible in logs rather than silent. With CMake, use
`-DNN_ENABLE_METAL=OFF`.

Some files move as pairs: `CPUBackend.cpp` ↔ `Core/ThreadPool.hpp`, and
`Tensor/Storage.hpp` ↔ `Core/AlignedAllocator.hpp`.

## Requirements

- C++20 compiler (Apple Clang 21+)
- CMake ≥ 3.16
- macOS on Apple Silicon (NEON intrinsics are unconditional)
- Metal GPU path is optional; shaders compile at runtime, no offline toolchain needed

## Reproducibility

`-ffast-math` is **deliberately not used**. It would let the compiler reassociate
floating-point arithmetic and change accumulation order in the GEMM kernels,
breaking bit-reproducibility for consuming projects. Speed obtained by silently
changing the meaning of the program is not a free win.

The register-blocked kernels *did* change accumulation order versus the original
scalar loops (partial sums per register tile, BLAS-style `beta=0` on the first
k-block). Results remain IEEE-754 and were verified against a double-precision
reference across 42 shape/sign combinations — worst relative error 1.6e-06
against a 4.9e-04 bound — but they are not bit-identical to pre-optimisation
output. Tests comparing against stored golden values need a tolerance.

## Documentation

| | |
|---|---|
| **[docs/USAGE.html](docs/USAGE.html)** | How to use the library, end to end |
| **[docs/OPTIMIZATION_NOTES.md](docs/OPTIMIZATION_NOTES.md)** | 13 lessons on making it fast, with derivations and failures |
| **[docs/ROADMAP.html](docs/ROADMAP.html)** | What's left, the techniques, and the maths |
| **[benchmark_results.md](benchmark_results.md)** | Full benchmark methodology and corrections |
| **[AGENTS.md](AGENTS.md)** · **[TASKS.md](TASKS.md)** | Development log and task tracker |

## AI usage declaration

This project uses AI assistance for code generation. Prompts are documented in
`prompts.md`.
