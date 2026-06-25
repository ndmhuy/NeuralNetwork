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

