# Optimization Notes

A record of how this library's compute kernels were made faster, written to be
read as lessons rather than as a changelog. Every number here was measured on the
machine described below; none is quoted from a textbook.

**Test machine.** Apple M1 (base): 4 Firestorm P-cores @ 3.2 GHz, 4 Icestorm
E-cores, 7-core GPU, 8 GB unified memory, fanless. macOS 15, Apple clang 21.
Reference point: PyTorch 2.13.0 with `BLAS_INFO=accelerate`.

**Hardware ceilings**, worth memorising because every result below is judged
against them:

| | fp32 peak |
|---|---|
| NEON, 4 P-cores (4 pipes x 4 lanes x 2 flops x 3.2 GHz) | 410 GFLOPS |
| NEON, all 8 cores | ~540 GFLOPS |
| GPU, 7 cores | ~2,270 GFLOPS |
| Memory bandwidth (measured, 4 threads, triad) | 36.7 GB/s |

---

## Lesson 0: A number you have not checked against physics is not a measurement

Two bugs in this project's own benchmarks, both of which produced confident,
committed, wrong conclusions. Learn to spot them before learning anything else.

**Bug 1 — the missing warmup.** `scripts/pytorch_bench.py` warmed up once at
128x128, then timed 256, 512 and 1024 with `iters = 2`. Metal Performance
Shaders compiles a kernel per shape on first use, so kernel compilation sat
*inside* the timed region for every size except 128.

| 1024x1024 MPS | reported | actual |
|---|---|---|
| time | 23.15 ms | 1.44 ms |
| implied throughput | 93 GFLOPS | 1,494 GFLOPS |

The report concluded this library's Metal backend was "1.19x faster than PyTorch
MPS". It was actually ~14x slower. **The tell was available without rerunning
anything:** 93 GFLOPS is 4% of a 2,270 GFLOPS GPU. No real kernel is that bad.
Always divide by the hardware peak.

**Bug 2 — the plausible-but-untested inference.** It was separately assumed that
the C++ numbers had been built at `-O0`, making the comparison unfair. Checking
`build/CMakeCache.txt` showed `CMAKE_BUILD_TYPE=Release`, and re-running the
preserved binary reproduced the published figures to within 1%. The inference
was reasonable and wrong.

**The habits that follow:**
- Report throughput (GFLOPS, GB/s) alongside time, so impossible numbers announce
  themselves.
- Warm up at *every* shape you time; JIT and driver caches are per-shape.
- Time at least 20 iterations; 2 measures startup.
- Before blaming the build, read the build's own record of itself.

---

## Lesson 1: Optimisation flags are not optional for this kind of code

`CMakeLists.txt` originally set no `-O` flag and no default `CMAKE_BUILD_TYPE`,
so a plain `cmake .. && make` produced a `-O0` library.

| build | matmul 1024^3 | VAE training step |
|---|---|---|
| `-O0` | 3263.79 ms | 2332.20 ms |
| `-O3` | 351.63 ms | 169.29 ms |

**9.4x and 13.7x.** For ordinary code `-O0` costs maybe 2-3x. It costs an order
of magnitude here because both the NEON intrinsics and the lazy expression
templates are *inline-or-nothing*: `vfmaq_f32` is a function call until the
optimiser turns it into one instruction, and an expression template that is not
inlined allocates and copies exactly the temporaries it exists to avoid.

The fix is a default build type, not a hardcoded flag — `-DCMAKE_BUILD_TYPE=Debug`
must still give you a debuggable build:

```cmake
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "..." FORCE)
endif()
```

A separate note on `-mcpu=native`: measured here it was worth **under 1.5%**,
inside run-to-run noise. Architecture flags are widely assumed to be free speed;
on this workload they were not, because the kernels were limited by memory
traffic rather than instruction selection. Measure before believing.

And what was *not* done: `-ffast-math`. It would allow the compiler to reassociate
floating-point arithmetic, changing accumulation order in the matmul kernels and
breaking bit-reproducibility for downstream projects. Speed obtained by silently
changing the meaning of the program is not a free win.

---

## Lesson 2: Arithmetic intensity decides whether you are compute- or memory-bound

The original matmul inner loop:

```cpp
for (int k = k0; k < k_end; ++k) {
    float32x4_t va = vdupq_n_f32(A[i * K + k]);
    float32x4_t vb = vld1q_f32(&B[k * N + j]);
    float32x4_t vc = vld1q_f32(&C[i * N + j]);   // load C
    vc = vfmaq_f32(vc, vb, va);
    vst1q_f32(&C[i * N + j], vc);                // store C -- every k!
}
```

Count one 4-wide iteration: **8 flops** (4 lanes x 1 FMA x 2), against a
16-byte load of `B`, a 16-byte load of `C`, and a 16-byte store of `C` — **48
bytes**. Arithmetic intensity:

```
I = 8 flops / 48 bytes = 0.167 FLOP/byte
```

Now compare against the machine's own ratio, its *balance point*:

```
I_ridge = P_peak / B_mem = 540 GFLOPS / 36.7 GB/s = 14.7 FLOP/byte
```

The kernel needs ~14.7 flops per byte to keep the arithmetic units fed and
supplies 0.167 — a factor of **88 short**. By the roofline model, attainable
performance is `min(P_peak, I x B_mem)` = `min(540, 0.167 x 36.7)` = **6.1
GFLOPS**.

Measured: 6.2 GFLOPS. The model predicted the result to within 2% before any
profiling, which is the point of computing intensity first.

Measured consequence — a flat line, which is the signature of a bandwidth-bound
kernel:

| size | GFLOPS |
|---|---|
| 128 | 6.9 |
| 256 | 7.0 |
| 512 | 7.4 |
| 1024 | 6.2 |

Cache tiling was already present (32x32 blocks) and did not help, because the
bottleneck was one level below the cache: the *registers*.

**Principle.** Compute flops-per-byte for your inner loop and compare it to your
machine's ratio. If you are below it, no amount of vectorisation helps — you must
reduce memory traffic.

---

## Lesson 3: Register blocking — the single largest win

The load and store of `C` happen every `k` only because `C` is kept in memory.
Keep it in registers instead, across the whole `k` range:

```cpp
// 4 rows x 16 columns of C = 16 NEON registers, live across the entire k loop.
float32x4_t c[4][4];
for (r,v) c[r][v] = vld1q_f32(...);          // load C ONCE

for (int k = k0; k < k1; ++k) {
    float32x4_t b0..b3 = vld1q_f32(brow + 0,4,8,12);   // 4 loads
    for (int r = 0; r < 4; ++r) {
        float32x4_t a = vdupq_n_f32(A[r*aRowStride + k*aKStride]);
        c[r][0] = vfmaq_f32(c[r][0], b0, a);
        c[r][1] = vfmaq_f32(c[r][1], b1, a);   // 16 FMAs total
        c[r][2] = vfmaq_f32(c[r][2], b2, a);
        c[r][3] = vfmaq_f32(c[r][3], b3, a);
    }
}
for (r,v) vst1q_f32(..., c[r][v]);            // store C ONCE
```

Now the inner iteration is **16 FMAs (128 flops)** against 4 `B` vector loads
(64 B) and 4 `A` scalar broadcasts (16 B) — `C` never touches memory:

```
I = 128 flops / 80 bytes = 1.6 FLOP/byte        (9.6x the naive kernel)
```

In general, for an `MR x NR` tile of `C` (NR counted in floats):

```
             2 * MR * NR              MR * NR
I(MR,NR) = -----------------  =  ------------------
            4 * (MR + NR)         2 * (MR + NR)
```

because each `k` step loads `MR` scalars of `A` and `NR` floats of `B` to perform
`MR*NR` FMAs. Two things fall straight out of that expression, and both matter:

- **Intensity grows with tile area but cost grows with its perimeter.** So for a
  fixed register budget you want the tile as *square* as possible. `4x16` gives
  `64/40 = 1.6`; `8x8` uses the same 16 vector accumulators but gives
  `64/32 = 2.0` — **25% more intensity for free.**
- **The register budget is the binding constraint**, and it is what stops you
  going wider: vector accumulators = `MR*NR/4`, plus `NR/4` for `B`, plus 1 for
  the `A` broadcast, must stay under ~32. `8x16` wants 32 accumulators alone and
  spills (Lesson 3), destroying the gain.

The shipped kernel uses `4x16`, which the formula says is ~25% below the optimum
at the same register cost. That is a live, quantified improvement — see "What is
still on the table".

**Why 4x16 specifically.** ARM has 32 NEON registers. The block uses 16 for
accumulators, 4 for the `B` vectors, 1 for the broadcast `A` — 21, leaving the
compiler headroom. Wider is not better: an 8x16 block needs 32 accumulators
alone, spills to the stack, and loses everything gained. **The register file is
the budget, and it is small.**

Measured, single-threaded:

| size | before | after | speedup |
|---|---|---|---|
| 512 | 41.45 ms | 3.61 ms | 11.5x |
| 1024 | 350.02 ms | 29.43 ms | 11.9x |

Single-core throughput reached **82 GFLOPS against the P-core's 102 GFLOPS peak
— 80% of theoretical.** That is the number to be proud of; it says the kernel
itself is close to optimal, and anything still missing is elsewhere.

### The same idea, three shapes

`C = A*B` and `C = A^T*B` differ *only* in how `A` is indexed, so one kernel
serves both by taking two strides instead of assuming one:

```cpp
A[r * aRowStride + k * aKStride]
// C = A*B    : aRowStride = K, aKStride = 1
// C = A^T*B  : aRowStride = 1, aKStride = M   (A stored [K x M])
```

`C = A*B^T` cannot use it. With `B` stored `[N x K]`, the columns of `B^T` are
strided, so the 16-wide vector load is impossible. But both `A` and `B` are now
contiguous *along k*, which suits a different form: accumulate a 4x4 block of
dot products in 16 registers along `k`, then reduce each horizontally once at the
end. 16 FMAs per 8 loads again — same intensity, different route.

**Principle.** The memory layout, not the mathematics, dictates the kernel.

---

## Lesson 3b: Runtime loop bounds silently defeat register blocking

A sequel to Lesson 3, and a warning that you can commit its mistake *while
implementing its fix*.

The first version of the rewritten `matmulTransB` handled full tiles and edge
tiles with one code path, using runtime bounds:

```cpp
int rows = std::min(4, mEnd - i);   // runtime value
int cols = std::min(4, N - j);      // runtime value
float32x4_t acc[4][4];
for (int r = 0; r < rows; ++r)
    for (int q = 0; q < cols; ++q)
        acc[r][q] = vfmaq_f32(acc[r][q], av[r], bv[q]);
```

It looked like a register-blocked kernel. It was not one. With `rows` and `cols`
unknown at compile time, the compiler cannot fully unroll the loops, cannot
prove which elements of `acc` are live, and **spills the accumulators to the
stack** — quietly reintroducing the exact load/store-per-iteration disease that
register blocking exists to cure. The source code *says* "16 accumulators in
registers"; the generated code disagrees.

Nothing announced this. Correctness tests passed. It surfaced only when a
`sample` profile of the training loop showed `matmulTransB` consuming **5x more
time than the other two GEMM variants combined** (21,693 samples vs 4,451) —
despite doing comparable flops.

The fix is structural: a *full-tile fast path* with compile-time constant bounds
(`for (int r = 0; r < kBlk; ++r)` where `kBlk` is `constexpr`), and a separate
runtime-bound path reserved for the edges, which are rare. After the split, the
whole training step went from 28.5-48.9 ms to ~18 ms.

**Two lessons.** First: register residency is a property of the *generated*
code, not the source; loop bounds the compiler cannot see through are enough to
lose it. Second: profile code you have just optimised with the same suspicion
you profiled the code it replaced. The hot spot had moved into my own week-old
kernel, and no amount of re-reading the source would have found it, because the
source looked right.

---

## Lesson 4: Cache blocking is the *second* thing, not the first

`kKC = 256` splits the `k` dimension so the working set stays L1/L2-resident.
This matters — but only once register blocking has made the kernel
compute-bound. The original code had cache tiling *without* register blocking and
ran at 6 GFLOPS.

Order matters: **registers, then cache, then threads.** Optimising an outer level
while an inner level is the bottleneck produces no measurable change, which is
how people conclude that "optimisation doesn't help".

---

## Lesson 5: Parallelism has a large fixed cost, and it is not what you think

The original `parallelFor` forked whenever the range exceeded 4096 elements.
Measured on elementwise add:

| elements | path | time | GB/s |
|---|---|---|---|
| 4,096 | serial | 1.04 us | 47.3 |
| 4,097 | threaded | 22.46 us | 2.2 |

**One extra element cost 21.6x.** The threshold was roughly 500x too low.

The obvious diagnosis was allocation: the old implementation created a
`shared_ptr<promise>` and a `shared_ptr<atomic>` per call, pushed a
`std::function` per chunk (a heap allocation each), and took the queue mutex
**once per chunk**. All of that was removed — a stack-allocated barrier, a POD
task with a type-erased function pointer, one mutex acquisition per call.

**The cost did not change.** It is still ~30 us.

| elements | serial | parallel | speedup |
|---|---|---|---|
| 4,096 | 1.4 us | 30.3 us | 0.05x |
| 65,536 | 36.8 us | 60.1 us | 0.61x |
| 1,048,576 | 558.4 us | 600.6 us | 0.93x |
| 4,194,304 | 3407.1 us | 1904.6 us | **1.79x** |

Because the cost was never bookkeeping — it is **the operating system waking
sleeping threads through a condition variable**. That is tens of microseconds and
no amount of allocation-removal touches it.

But the ~30 us alone does not explain a crossover as high as 2M elements. A naive
break-even would put it far lower:

```
n* = T_fork / (b * (1/B_1  -  1/B_P))
   = 30 us / (12 B * (1/18.8 - 1/36.7) GB/s)   ~=  96,000 elements
```

Measured crossover: ~2M, over 20x higher. The missing term is **cache**. Below
the last-level cache a single core already runs at *cache* bandwidth, not DRAM
bandwidth, so there is no memory-level parallelism for extra cores to exploit —
they add wakeup cost and nothing else. Parallelism only pays once the working set
spills to DRAM:

```
n* ~= C_LLC / b = 12 MB / 12 B  =  1,048,576 elements
```

which is exactly where the measured table turns over (0.93x at 1.05M, 1.79x at
4.2M). `kParallelThreshold` is set to 2^21 = 2,097,152 — one binary step above
the predicted crossover, as a margin.

**The general rule: for a bandwidth-bound kernel, the parallel threshold is a
property of the cache hierarchy, not of the thread pool.**

For a *compute*-bound kernel the naive model does apply, because there is real
work to divide at any size:

```
n* = T_fork / (t_op * (1 - 1/P))
   = 30 us / (2.3 ns * (1 - 1/7))  ~=  15,000 elements
```

with `t_op ~= 2.3 ns` measured for `expf`. That is ~140x lower than the
bandwidth-bound threshold for the same pool — the same reason the two gates
below have to differ.

This also means an *element count* is the wrong gate for a matmul, where the work
per row is `O(N*K)` rather than `O(1)`. Hence two entry points:

- `parallelFor(start, end, f)` — element-count heuristic, for elementwise work.
- `parallelForBlocked(start, end, grain, f)` — the caller has already decided the
  work justifies forking, and `grain` keeps chunk boundaries aligned to the
  register block.

The matmul gates on `M*N*K >= 4.19M` MACs instead.

### One threshold cannot serve ops with different per-element cost

The 2M threshold above was calibrated on elementwise ADD: ~0.9 ns/element,
bandwidth-bound. Then a profile showed `expf` high in the training step: the
decoder's sigmoid over a 512x784 tensor (401K elements) was running *serially*,
because 401K < 2M. But `expf` costs ~8 ns/element — nearly 10x the work per
element — so its fork break-even sits nearly 10x lower. Measured at exactly that
shape:

| sigmoid, 401,408 elements | time |
|---|---|
| serial | 917.9 us |
| forked | 321.3 us (**2.86x**) |

The threshold was leaving a free 2.9x on the table for every sigmoid, tanh, GELU
and SiLU call at batch scale, while remaining correct for add/mul.

The fix is to gate on estimated **work**, not element count: transcendental ops
now fork above 128K elements while plain arithmetic keeps the 2M gate. Note the
shipped 128K is ~8x above the 15K the formula predicts — deliberately
conservative, and therefore still leaving wins on the table at 16K-128K. Lowering
it is a measurement away. (The same
reasoning, taken further, is why matmul gates on `M*N*K` rather than any element
count at all — its cost per row is O(N*K).) A related micro-lesson from the same
profile: `std::uniform_real_distribution<float>` over `mt19937` costs ~8 ns per
draw; dropout only needs an unbiased keep/drop coin, which a raw xorshift128+
word compared against a threshold provides at ~1 ns with no loss that matters.

**Two general points.** First, a wrong hypothesis that is *cheap to test* is
still worth testing — but test it before rewriting on the strength of it.
Second: the standard next step here is a bounded spin before sleeping (what
OpenMP calls an active wait policy), which trades idle CPU for ~1 us wakeups.
That was deliberately not done: this library is vendored into a 60 Hz game loop
where burning cores while idle is worse than a slow fork.

---

## Lesson 6: Never write memory you are about to overwrite

Two instances of the same mistake.

**Zero-filling outputs.** `Storage`'s constructor was `data_(size, 0.0f)` — every
tensor zero-filled at allocation. But most tensors in a forward or backward pass
are *outputs* that a kernel immediately fills completely, so the zero-fill is a
whole extra pass over the buffer. A training step allocates ~175 tensors.

`std::vector` cannot hand out uninitialised elements — but `allocator_traits`
routes element construction through the allocator, so an allocator whose
`construct()` does `::new (p) T;` (default-init, no initialiser) leaves the bytes
alone:

```cpp
template <typename U> void construct(U* p) { ::new (static_cast<void*>(p)) U; }
```

`Tensor::empty(shape)` uses it. Measured on a 401,408-element tensor:

| | time |
|---|---|
| `Tensor({401408})` | 14.879 us |
| `Tensor::empty({401408})` | 0.222 us |

**67x cheaper.** This is only safe where every element is provably written first,
which is why it is opt-in rather than the default. An uninitialised buffer that
*is* read before writing is a genuine bug that will look like random noise.

**Zeroing C in matmul.** The kernel accumulated into `C`, so `C` had to start at
zero — a `memset` over the whole output, on top of Storage's zero-fill. BLAS
solves this with `beta`: on the *first* k-block, overwrite; afterwards,
accumulate.

```cpp
const bool accumulate = (k0 != 0);   // beta = 0 on the first block
```

Both passes over the output disappear. Note the interaction: this is what makes
`Tensor::empty` safe for the matmul output in the first place. Optimisations
compose, and sometimes one is a precondition for another.

---

## Lesson 7: The GPU needs the same idea, with a much smaller register budget

The original Metal kernel gave one thread per output element:

```metal
float s = 0;
for (uint k = 0; k < K; ++k) s += A[r*K + k] * B[k*N + c];
C[r*N + c] = s;
```

Every thread streams a full row and column from device memory and reuses nothing:
**104 GFLOPS, ~5% of this GPU's peak.** Identical disease to Lesson 2.

The fix is structurally the same, one level down. A threadgroup of 256 threads
stages a 64x16 block of `A` and a 16x64 block of `B` into `threadgroup` memory
(fast, shared, explicitly managed — the GPU's analogue of L1), then each thread
computes a **4x4 sub-block of C in registers**: 16 FMAs per 8 threadgroup reads.

Two failed attempts are more instructive than the success:

**`simdgroup_float8x8` is a dead end on M1.** Metal exposes hardware matrix
instructions, and the natural assumption is that this is how MPS reaches 1,494
GFLOPS. Measured: **139 GFLOPS, 4x *behind* plain tiling.** The M1's GPU family
has no fp32 matrix hardware, so the instruction is emulated. The right tool for
the wrong generation is still the wrong tool.

**8x8 per thread is 12x slower than 4x4.** Carrying the CPU intuition "bigger
block, better reuse" upward gives 64 accumulators per thread, which overflows the
M1's per-thread register file and spills to device memory:

| per-thread tile | GFLOPS |
|---|---|
| 2x2 | 482 |
| **4x4** | **574** |
| 8x8 | 49 |

The GPU's sweet spot is *smaller* than the CPU's, because a GPU core divides its
register file among many resident threads. **The principle transfers; the
constant does not.**

---

## Lesson 8: On an accelerator, per-operation overhead can exceed the operation

With the good kernel in place the same matmul measured 273 GFLOPS in the library
but 574 GFLOPS in a standalone harness. The gap was not the kernel — it was
everything around it. Each call did:

```objc
newBufferWithBytes(A);   // allocate + copy 4 MB
newBufferWithBytes(B);   // allocate + copy 4 MB
newBufferWithLength(C);  // allocate 4 MB
... dispatch ...
commit; waitUntilCompleted;   // full pipeline stall
memcpy(C, contents);     // copy 4 MB back
```

Three allocations per call, in a training loop where the same shapes recur
thousands of times. Replacing them with a grow-only pool:

| 1024^3 on GPU | time | GFLOPS |
|---|---|---|
| naive kernel | 20.59 ms | 104 |
| + register tiling | 7.85 ms | 273 |
| + buffer pool | 6.03 ms | **356** |

**3.4x, and only the first step was about arithmetic.** The remaining gap to 574
is the three 4 MB copies, which need the tensor's own memory to be page-aligned
so it can be wrapped with `newBufferWithBytesNoCopy` — genuinely zero-copy on
unified memory. Not done yet.

A related trap this exposed: `MetalBackend` delegates 44 operations to the CPU
backend with the comment "Fallback to CPU for now", including `matmulTransA` and
`matmulTransB` — the entire backward pass. The GPU backward was never on the GPU.
Ten of those have working GPU implementations sitting unused in
`MetalBackendImpl`. Wiring them up is *still* not obviously right: after the CPU
kernel got 40x faster, `sgdStep` on the GPU would pay ~100 us of dispatch per
parameter tensor to do a few microseconds of arithmetic. **Offloading is only a
win when the work per dispatch exceeds the cost of dispatching.**

---

## Lesson 8b: When the model and the profiler disagree, the profiler is right

After the CPU GEMM rewrite, arithmetic said the backward pass should cost ~3 ms
(backward GEMMs are ~2x forward's flops, forward measured ~4 ms... scaled by
shape). It measured 24-44 ms. Rather than theorise about the gap, ten seconds of
`sample` (macOS's built-in sampling profiler — no instrumentation, no rebuild)
answered it:

```bash
./training_loop &            # run the real workload
sample <pid> 10 -file out.txt
grep -A40 "Sort by top of stack" out.txt
```

The inverted call tree put 80% of all compute in ONE symbol — `matmulTransB` —
which led directly to Lesson 3b. A second profile after that fix surfaced the
serial sigmoid (Lesson 5) and the dropout RNG cost, neither of which any
model-driven analysis had predicted. Earlier in this project, averaged reasoning
("~970 us/op across ~175 ops") had produced a per-op-overhead narrative that a
single direct measurement later overturned; the profile is what replaced
narrative with an address.

**Habits:** profile the *real* workload, not a proxy; read the inverted tree
(time by leaf symbol) before the call graph; treat any function you recently
wrote as a suspect equal to the code it replaced; and re-profile after every
fix, because removing the top item promotes a new one that was invisible behind
it.

One caution from the same afternoon: a step-time regression (18.4 -> 26.1 ->
40.5 ms) appeared immediately after two *improvements* landed. An isolated
micro-test showed both changes were wins. The real causes, in order of
discovery: the fanless machine throttling under an hour of sustained
benchmarking, and then — found by finally running `uptime` — **another agent's
game-training process consuming a full core on the same machine, with a load
average of 26 on 8 cores.** Wall-clock numbers taken minutes apart do not form
a before/after pair unless the machine's total load is part of the record.
Measurement hygiene starts with `uptime` and `ps`, not with your own binary;
when end-to-end numbers look impossible, isolate the change in a micro-benchmark
and trust that instead.

---

## Lesson 9: Know which ceiling you cannot move

PyTorch's CPU matmul reaches 607-757 GFLOPS on this machine. That is *above* the
~540 GFLOPS NEON peak — which is the proof that it is not using NEON at all.
Apple's Accelerate dispatches fp32 GEMM to the **AMX matrix coprocessor**, a
separate block that is undocumented and unreachable from `arm_neon.h` on M1
through M3.

So there is a hard ceiling: a *perfectly* tuned NEON GEMM tops out near **0.31x
of PyTorch CPU** on this hardware. After the work in Lessons 3-6 this library
measures about 0.33x — meaning the remaining gap is essentially all coprocessor
access, not code quality.

This is worth stating precisely rather than treating as failure. "Within 3x of
vendor-tuned BLAS running on a coprocessor I cannot address, at 80% of
single-core theoretical NEON peak" is a real result. "0.01x, cause unknown" is
not.

From **M4 onward** Apple exposes this capability architecturally as **SME2**,
with public intrinsics in `arm_sme.h` (already shipping in Apple clang 21) and a
runtime check:

```bash
sysctl hw.optional.arm.FEAT_SME hw.optional.arm.FEAT_SME2
```

On such a machine the ceiling moves from ~0.31x to an estimated 0.6-0.85x, from
portable intrinsics. Gate it at runtime, not compile time.

---

## Lesson 10: Where this library is genuinely faster than PyTorch

Not everywhere is a losing battle. On bandwidth-bound elementwise work, both
implementations hit the same memory wall, and PyTorch's per-operation dispatch
and allocation cost is pure loss:

| operation, 256 MB arrays | throughput |
|---|---|
| PyTorch CPU `a + b` | 22.0 GB/s |
| PyTorch CPU `relu` | 22.8 GB/s |
| hand-written NEON, 4 threads | **36.7 GB/s** |

~1.7x, and it generalises: **specialisation beats generality when the operation
is not compute-bound.** PyTorch's `a @ b` must handle arbitrary strides,
non-contiguous views, broadcasting, dtype promotion and autograd recording before
a single float is multiplied. If you know your tensors are contiguous fp32 on one
device, you skip all of it.

The direction that follows is *fusion*. Eager PyTorch must materialise every
intermediate, so `Linear -> BatchNorm -> ReLU` is three round trips through
memory. A fused kernel does one. That is a 2-3x reduction in memory traffic that
eager PyTorch cannot answer by construction — though note `torch.compile` exists
precisely to do this, so the honest claim is "faster than *eager* PyTorch on
fused chains".

---

## Results

Baseline is this repository before the work described above, same machine, same
`-O3` build.

### CPU matmul

| size | before | after | speedup |
|---|---|---|---|
| 128 | 0.60 ms | 0.05 ms | 12x |
| 256 | 4.71 ms | 0.20 ms | 24x |
| 512 | 42.84 ms | ~1.2-1.6 ms | ~30x |
| 1024 | 351.63 ms | ~8.8-12.4 ms | **~30-40x** |

### VAE training step (batch 512, 784 -> 16)

| | before | after |
|---|---|---|
| forward + loss | 42.75 ms | 4.0-4.5 ms |
| backward + opt | 126.54 ms | 24.5-44 ms |
| **total** | **169.29 ms** | **~28-39 ms** |

### Versus PyTorch

| | before | after | ceiling |
|---|---|---|---|
| matmul 1024, CPU | 0.008x | **~0.24-0.33x** | 0.31x (AMX) |
| VAE step, CPU | 0.041x | **~0.18-0.25x** | — |

**A measurement caveat, stated because it matters.** This is a fanless M1 Air. Under
sustained CPU+GPU load it throttles substantially, and the ranges above are real
run-to-run spread, not rounding: the same binary measured 8.84 ms and 14.37 ms for
1024^3 minutes apart. Single-number claims about this machine should be distrusted,
including mine. The speedups (~30-40x) are an order of magnitude larger than the
thermal spread (~35%), so the conclusions hold — but the third significant figure
does not exist.

---

## What is still on the table

Roughly in order of expected value:

1. **Fuse `Linear -> BatchNorm -> activation`** as a GEMM epilogue: apply bias,
   normalisation and activation while the output tile is still in registers.
   This is the one item that could beat eager PyTorch rather than approach it.
2. **Pack A/B panels in the CPU GEMM** (full Goto-style blocking): the tuned
   packed harness measured 267 GFLOPS where the current unpacked library kernel
   sits at ~170-240; worth maybe 1.2-1.5x on GEMM-bound steps.
3. **Page-align tensor storage** so Metal buffers can wrap it with
   `newBufferWithBytesNoCopy` — removes the remaining three 4 MB copies per GPU
   matmul.
4. **Batch Metal work into one command buffer per forward/backward pass** instead
   of one per operation, with a single sync at the end.
5. **A tensor memory pool**, so the ~175 allocations per step become ~0. (The
   worst of this was already removed by `Tensor::empty` — what remains is malloc
   traffic, not the zero-fill.)
6. **Vectorised transcendentals**: a NEON polynomial `expf` would give another
   ~4x on sigmoid/tanh/GELU beyond the threading fix — deliberately NOT done,
   because approximating `expf` changes results in a way reassociation does not,
   and a downstream consumer depends on reproducible semantics.
7. **`batchNormBackward`** shows ~1.5% in the profile: serial per-feature loops,
   parallelisable if it ever matters.
8. **SME2 GEMM** on M4 and later, runtime-gated (Lesson 9).
9. **Bounded spin in the ThreadPool** — only if the power cost is acceptable to
   consumers (Lesson 5).

## Method, in one paragraph

Measure before changing anything. Compute what the hardware *could* do and judge
the measurement against it, because a ratio to peak exposes bugs that a
millisecond figure hides. Fix the innermost bottleneck first — registers, then
cache, then threads — since optimising an outer level while an inner one binds
produces no change and teaches the wrong lesson. Verify numerically after every
kernel change, on shapes that do not divide evenly by your block sizes, against a
higher-precision reference, with the output buffer poisoned beforehand so a
missing write cannot masquerade as a zero. And when a hypothesis fails — the
allocation-free ThreadPool, the simdgroup kernel, the 8x8 GPU tile — record it.
The failures above cost real time and are the most transferable part of this
document.
