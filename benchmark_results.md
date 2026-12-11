# Benchmark Report: Custom C++ DL Library vs. PyTorch

Hardware: Apple M1 base (4x Firestorm @ 3.2 GHz, 4x Icestorm, 7-core GPU, 8 GB
unified memory, fanless). PyTorch 2.13.0 (`BLAS_INFO=accelerate`), Apple clang 21.

- **C++ CPU**: ARM NEON, register-blocked GEMM + ThreadPool, `-O3 -DNDEBUG -mcpu=native`
- **C++ GPU**: custom Metal compute shaders, register-tiled GEMM
- **PyTorch CPU**: ATen + Apple Accelerate (dispatches fp32 GEMM to the AMX coprocessor)
- **PyTorch GPU**: Metal Performance Shaders (MPS)

GFLOPS columns are included deliberately: a millisecond figure can look plausible
while being physically impossible, and a throughput figure makes that obvious.
That is how both measurement bugs described below were caught.

**How the optimisations were done, and why**, is written up as a set of lessons in
**[docs/OPTIMIZATION_NOTES.md](docs/OPTIMIZATION_NOTES.md)** — including the three
approaches that failed.

---

## Measurement caveat, stated up front

This is a **fanless** M1. Under sustained CPU+GPU load it throttles substantially.
The same binary measured **8.84 ms and 14.37 ms** for a 1024^3 matmul minutes
apart. Ranges below are real run-to-run spread, not rounding.

The speedups (~30-40x) are an order of magnitude larger than the thermal spread
(~35%), so the conclusions are robust — but do not trust any third significant
figure here, including ours.

A second confounder surfaced during the follow-up optimisation pass: a separate
project's training process was running on the same machine (load average 26 on
8 cores), making end-to-end step timings unusable for a while. The post-fix VAE
step measured **18.4 ms** under comparable load to the 28.5-48.9 ms baseline;
later, worse-looking numbers (26-40 ms) were contention, verified by isolating
each change in micro-benchmarks (see docs/OPTIMIZATION_NOTES.md, Lesson 8b).
Re-measure on a quiet machine before quoting these figures.

---

## 1. Matrix Multiplication

### CPU: C++ NEON vs PyTorch (Accelerate/AMX)

| Size | C++ before | C++ now | C++ GFLOPS | PyTorch | PyTorch GFLOPS | Ratio now |
|------|-----------|---------|------------|---------|----------------|-----------|
| 128 | 0.60 ms | **0.05 ms** | 84 | 0.006 ms | 676 | 0.12x |
| 256 | 4.71 ms | **0.20 ms** | 168 | 0.044 ms | 757 | 0.22x |
| 512 | 42.84 ms | **1.2-1.6 ms** | 168-224 | 0.442 ms | 607 | 0.28-0.37x |
| 1024 | 351.63 ms | **8.8-12.4 ms** | 173-243 | 2.908 ms | 738 | 0.24-0.33x |

**~30-40x faster than before, and now at the AMX-imposed ceiling.** A perfectly
tuned NEON GEMM cannot exceed ~0.31x of PyTorch CPU on M1-M3, because Accelerate
uses a matrix coprocessor that NEON intrinsics cannot reach (Lesson 9). At
0.24-0.33x, essentially all of the remaining gap is coprocessor access rather
than code quality. Single-core throughput is 82 GFLOPS against the P-core's
102 GFLOPS peak — 80% of theoretical.

### GPU: C++ Metal vs PyTorch MPS

| Size | C++ before | C++ now | C++ GFLOPS | MPS | MPS GFLOPS | Ratio now |
|------|-----------|---------|------------|-----|------------|-----------|
| 128 | 0.48 ms | **0.35 ms** | 12 | 0.045 ms | 93 | 0.13x |
| 256 | 1.53 ms | **0.65 ms** | 52 | 0.094 ms | 356 | 0.14x |
| 512 | 6.09 ms | **2.3-2.4 ms** | 112-169 | 0.257 ms | 1,046 | 0.11x |
| 1024 | 22.27 ms | **6.0-11.1 ms** | 193-356 | 1.437 ms | 1,494 | 0.13-0.24x |

**3.4x faster than before** (104 -> 356 GFLOPS measured in isolation at 1024^3),
from replacing a one-thread-per-element kernel with a register-tiled one and
pooling the per-call buffer allocations. Still behind MPS: the remaining gap is
three 4 MB host/device copies per call, which need page-aligned tensor storage to
eliminate.

## 2. Deep Residual VAE Training Step

Batch 512, input 784, latent 16. Roughly 840 MFLOP of GEMM per full step.

### CPU

| Phase | before | now | PyTorch | Ratio now |
|-------|--------|-----|---------|-----------|
| Forward + Loss | 42.75 ms | **4.0-4.5 ms** | 3.33 ms | 0.74-0.83x |
| Backward + Opt | 126.54 ms | **24.5-44 ms** | 3.66 ms | 0.08-0.15x |
| **Total Step** | **169.29 ms** | **28.5-48.9 ms** | 6.99 ms | **0.14-0.25x** |

Forward is now within ~1.2-1.4x of PyTorch. Backward lags because it is dominated
by `matmulTransA`/`matmulTransB` plus ~175 tensor allocations and autograd nodes
per step.

### GPU

| Phase | before | now | PyTorch MPS |
|-------|--------|-----|-------------|
| Forward + Loss | 15.56 ms | 14.6-15.0 ms | 1.84 ms |
| Backward + Opt | 130.92 ms | 27.5-86 ms | 8.67 ms |
| Total Step | 146.48 ms | 42.5-100.5 ms | 10.51 ms |

Note PyTorch is itself *slower* on MPS than CPU for this model (10.51 vs 6.99 ms):
at these layer widths there is not enough work per kernel to cover dispatch
latency. The same effect, larger, applies here.

## 3. Where this library is faster than PyTorch

Bandwidth-bound elementwise work — both hit the same memory wall, and PyTorch's
per-op dispatch and allocation cost is pure loss:

| operation, 256 MB arrays | throughput |
|---|---|
| PyTorch CPU `a + b` | 22.0 GB/s |
| PyTorch CPU `relu` | 22.8 GB/s |
| hand-written NEON, 4 threads | **36.7 GB/s (~1.7x)** |

---

## What changed

Full derivations, measurements and failed attempts in
[docs/OPTIMIZATION_NOTES.md](docs/OPTIMIZATION_NOTES.md).

1. **Register-blocked GEMM** (Lesson 3). The old inner loop loaded and stored `C`
   on every `k` iteration — 8 flops per 12 bytes, against a machine needing ~15
   flops/byte. Holding a 4x16 block of `C` in NEON registers across the whole
   k-range raised arithmetic intensity ~20x. 6.2 -> 243 GFLOPS.
2. **Matmul now actually threads** (Lesson 5). It called
   `parallelFor(0, M, ...)`, and `parallelFor` ran serially below 4096, so every
   matmul in the previous report ran on **one core**. It now gates on `M*N*K` and
   forks with register-block-aligned chunks.
3. **ThreadPool fork/join rewritten and its threshold corrected** (Lesson 5).
   Crossing the old 4096 threshold cost 21.6x. Fork/join is ~30 us — dominated by
   OS thread wakeup, not bookkeeping — so the threshold is now 2M elements,
   measured.
4. **Stopped writing memory about to be overwritten** (Lesson 6). `Storage`
   zero-filled every tensor; `Tensor::empty()` skips it where a kernel fills the
   buffer completely (67x cheaper for a 401K-element tensor). Matmul uses BLAS-style
   `beta=0` on the first k-block, removing the output `memset` entirely.
5. **Register-tiled Metal kernel + buffer pool** (Lessons 7, 8). 104 -> 356 GFLOPS.
6. **`Linear` bias broadcast** no longer makes one backend call per batch row
   (512 dispatches for a batch of 512).
7. **`matmulTransB` register-spill fix** (Lesson 3b). The first rewrite of this
   kernel used runtime loop bounds, so the compiler spilled its 16 accumulators
   to the stack — profiling showed it costing 5x more than the other two GEMMs
   combined. A compile-time full-tile fast path fixed it; accumulation order is
   unchanged (verified bit-identical errors on the reference suite).
8. **Cost-aware parallel gate for transcendental ops** (Lesson 5). The 2M
   element threshold was calibrated on add (~0.9 ns/element); expf costs ~8x
   that, so sigmoid over 512x784 ran serially. Sigmoid/tanh/GELU/SiLU now fork
   above 128K elements: 918 -> 321 us (2.86x) at exactly that shape.
9. **Dropout RNG** switched from `uniform_real_distribution(mt19937)` (~8 ns per
   draw) to a raw xorshift128+ threshold comparison (~1 ns), and its mask uses
   `Tensor::empty`. Dropout masks are inherently random; no reproducibility
   contract is affected.

### Corrections to the previous revision of this report

**The MPS figures were wrong, and the old report was too optimistic.**
`scripts/pytorch_bench.py` warmed up only at 128x128 then timed with `iters = 2`,
leaving per-shape kernel compilation inside the timed region. Real MPS at 1024^3
is 1.44 ms, not 23.15 ms — 16x off. The claim that this library's Metal backend
was **"1.19x and 1.23x faster than PyTorch MPS"** was entirely an artifact and has
been withdrawn. The tell was that 23.15 ms implies 93 GFLOPS, about 4% of this
GPU's peak. Harness fixed: per-shape warmup, 10 warmup / 20-50 timed iterations.

**The old C++ figures were not `-O0`.** It was inferred that they were, which
would have made the comparison unfair. Checked: the previous `build/CMakeCache.txt`
recorded `CMAKE_BUILD_TYPE=Release`, the compile line was `-O3 -DNDEBUG`, and the
preserved binary reproduced the published numbers within 1% (351.63 vs 348.03 ms).
The 0.008x ratio was real, not a build artifact — it was the unblocked,
single-threaded kernel. Separately, `-mcpu=native` proved worth **under 1.5%** on
this workload.

`cmake .. && make` *did* previously produce a `-O0` library, which is a genuine
defect for anyone vendoring this code (9.4x slower on matmul, 13.7x on a VAE step).
`CMakeLists.txt` now defaults `CMAKE_BUILD_TYPE` to Release. It just never
affected these benchmarks.

---

## Reproducing

```bash
rm -rf build && mkdir build && cd build && cmake .. && make -j8
./nn_cpu_vs_gpu_bench                     # C++ figures
cd .. && ./venv/bin/python scripts/pytorch_bench.py   # PyTorch figures (JSON)
python scripts/run_benchmarks.py          # regenerate raw tables
```

`scripts/run_benchmarks.py` writes **`benchmark_tables.md`**, not this file. This
report is curated: the methodology notes, the corrections above and the analysis
cannot be derived from timings, and an earlier version of that script overwrote
this file wholesale — which would have silently deleted the retraction above.

`cmake ..` with no arguments configures Release (`-O3 -DNDEBUG`) plus
`-mcpu=native` where supported. `-ffast-math` is deliberately NOT used: consuming
projects depend on reproducible IEEE-754 float semantics, and it would change
accumulation order in the matmul kernels.
