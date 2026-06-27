# prompts.md — AI Usage Declaration & Prompt Log

> This file tracks all AI prompts and keywords used during the development of the CS200 C++ Deep Learning Library.

---

## Session 1 — Project Setup & Architecture (2026-06-25)

### Prompt 1: Project Initialization
**Keywords**: AGENTS.md, SKILL.md, C++ Deep Learning, Neural Network, PyTorch, C# port
**Summary**: Learn from existing projects (CS202-Cpp, SuperMarioGame) and create comprehensive AGENTS.md and SKILL.md for the CS200 C++ Deep Learning library project. Referenced the C# NeuralNetwork project at `/Users/huynguyen/Projects/Perceptron` for architecture porting.

### Prompt 2: Architecture Design
**Keywords**: bare-metal, parallelization, GPU, design patterns, computation, architecture
**Summary**: Design high-performance architecture with near-bare-metal computation (NEON SIMD, tiled matmul), parallelization (ThreadPool), GPU calculation (Metal), and 13 design patterns. Benchmarked float vs double on M1 (float 2× faster).

### Prompt 3: Architecture Approval & Artifacts
**Keywords**: backend abstraction, learning plan, incremental, zero dependency, float, computational graph, class diagram, spec, tasks
**Summary**: Approved architecture with: backend abstraction (Strategy pattern), incremental 4-phase learning plan, zero dependencies, float32 (benchmarked 2× faster), computational graph/autograd engine. Exported class diagram (Mermaid), full SPEC, and 63-task phased checklist.

## Session 2 — Migration to C++20 (2026-06-25)

### Prompt 1: C++20 Standard Upgrade
**Keywords**: C++20 standard, migration, CMakeLists.txt, std::span, concepts, std::jthread, std::format, artifacts
**Summary**: Migrated the entire project configuration and all documentation artifacts (AGENTS.md, README.md, TASKS.md, implementation_plan.md, SKILL.md) from C++17 to C++20. Added specific guidelines for leveraging C++20 features (concepts, std::span, std::jthread, std::format) and successfully verified compilation under Apple Clang 21+.

## Session 3 — Tensor Family Analysis & Optimization (2026-06-26)

### Prompt 1: Architecture Analysis
**Keywords**: Tensor, Matrix, Vector, Sequential, Backend, CPUBackend, Strategy pattern, computational graph, PyTorch comparison
**Summary**: Deep analysis of the Tensor family and Model architecture against project criteria (fast, bare-metal, PyTorch-like, computational graph). Identified 12 specific issues including hardcoded CPUBackend coupling, missing size_ caching, broken clone() for non-contiguous tensors, and manual transpose loops in Linear backward.

### Prompt 2: reshape/view PyTorch Semantics
**Keywords**: reshape, view, contiguous, isContiguous, broadcasting, size optimization, PyTorch semantics
**Summary**: Analyzed PyTorch reshape() vs view() semantics. Implemented: cached size_ member, isContiguous(), contiguous(), fixed reshape()/view() split, fixed clone() for non-contiguous tensors, replaced scalar copy loops with std::copy/std::fill, Linear backward uses Matrix::transpose().contiguous().

### Prompt 3: Design Questions
**Keywords**: Backend int n, protected constructor, strides() vs strides_, OOP access control
**Summary**: Explained why Backend takes raw float* + int n (decoupling from Tensor metadata for SIMD/GPU), why Tensor's view constructor is protected (encapsulation), and why Matrix/Vector use strides() getters instead of strides_ members (C++ protected access rules on other-type instances).

## Session 4 — Phase 1 Completion (2026-06-27)

### Prompt 1: Implement Remaining Phase 1
**Keywords**: SGD step, momentum, zeroGrad, DataLoader, shuffle, batch, y=x² regression, training loop, MSE loss, early stopping
**Summary**: Implemented all remaining Phase 1 tasks: Optimizer::zeroGrad(), SGD::step() with optional momentum, DataLoader (shuffle, getBatch, numBatches, operator[]), main.cpp y=x² regression demo matching C# Program.cs (5000 samples, same network topology). Training converges from MSE 983 to 2.1 in 90 epochs. Test predictions within 0.5 of true values.
