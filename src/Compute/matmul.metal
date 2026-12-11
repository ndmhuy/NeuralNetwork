#include <metal_stdlib>
using namespace metal;

// ── Matrix Multiplication Kernel (Row-Major) ──
// Calculates: C[M x N] = A[M x K] * B[K x N]
//
// REGISTER-TILED. The previous version assigned one thread per output element,
// so every thread streamed a full row of A and column of B from device memory
// and reused nothing: measured 104 GFLOPS, about 5% of this GPU's fp32 peak.
//
// This version applies the same idea that fixed the CPU kernel, one level down:
//   * a threadgroup of 256 threads (16x16) cooperatively stages a 64x16 block of
//     A and a 16x64 block of B into `threadgroup` memory (fast, shared),
//   * each thread then computes a 4x4 sub-block of C held in REGISTERS,
//     performing 16 fused multiply-adds per 8 threadgroup-memory reads.
//
// Tile size is a register-pressure trade-off, and bigger is NOT better: an 8x8
// per-thread variant (64 accumulators) overflows the M1's per-thread register
// file and spills to device memory, measuring 12x SLOWER than this 4x4 version.
// A simdgroup_float8x8 variant was also tried and is a dead end on M1 -- that
// GPU family has no fp32 matrix hardware, so the operation is emulated and lands
// 4x behind plain tiling.
//
// See docs/OPTIMIZATION_NOTES.md, "Lesson 7".
kernel void matmul(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],

    // Which 64x64 tile of C this threadgroup owns.
    uint2 tgid [[threadgroup_position_in_grid]],
    // This thread's flat index within the 256-thread threadgroup.
    uint tidx [[thread_index_in_threadgroup]]
) {
    const uint M = dims.x, K = dims.y, N = dims.z;
    const uint TM = 64, TN = 64, TK = 16, TT = 4;

    // Staging buffers in threadgroup memory: 4 KB each.
    threadgroup float As[TK * TM];   // stored [k][m] so each thread's 4 A values are contiguous
    threadgroup float Bs[TK * TN];   // stored [k][n]

    const uint tr = tidx >> 4;       // 0..15  -> this thread's row within the tile
    const uint tc = tidx & 15;       // 0..15  -> this thread's column within the tile

    // The 4x4 accumulator block. These stay in registers for the whole k loop,
    // which is the entire point of the kernel.
    float acc[TT][TT];
    for (uint i = 0; i < TT; ++i)
        for (uint j = 0; j < TT; ++j) acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < K; k0 += TK) {
        // Cooperative load. All 256 threads stride through the tile together, so
        // consecutive threads read consecutive addresses (coalesced).
        for (uint idx = tidx; idx < TM * TK; idx += 256) {
            uint r = idx >> 4, k = idx & 15;
            uint gr = tgid.y * TM + r, gk = k0 + k;
            As[k * TM + r] = (gr < M && gk < K) ? A[gr * K + gk] : 0.0f;
        }
        for (uint idx = tidx; idx < TK * TN; idx += 256) {
            uint k = idx >> 6, c = idx & 63;
            uint gk = k0 + k, gc = tgid.x * TN + c;
            Bs[k * TN + c] = (gk < K && gc < N) ? B[gk * N + gc] : 0.0f;
        }
        // Every thread must finish loading before any thread reads the tile.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < TK; ++k) {
            // 8 threadgroup reads...
            float a[TT], b[TT];
            for (uint i = 0; i < TT; ++i) a[i] = As[k * TM + tr * TT + i];
            for (uint j = 0; j < TT; ++j) b[j] = Bs[k * TN + tc * TT + j];
            // ...feeding 16 FMAs. This ratio is what the tiling buys.
            for (uint i = 0; i < TT; ++i)
                for (uint j = 0; j < TT; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        // Do not overwrite the tile while other threads are still reading it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < TT; ++i)
        for (uint j = 0; j < TT; ++j) {
            uint gr = tgid.y * TM + tr * TT + i;
            uint gc = tgid.x * TN + tc * TT + j;
            if (gr < M && gc < N) C[gr * N + gc] = acc[i][j];
        }
}

// ── Transposed A Matrix Multiplication Kernel ──
// Calculates: C = A^T * B
// A is [K x M] (meaning A transpose is [M x K]), B is [K x N], C is [M x N]
kernel void matmul_trans_a(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint M = dims.x;
    uint K = dims.y;
    uint N = dims.z;

    uint row = gid.y;
    uint col = gid.x;

    if (row >= M || col >= N) {
        return;
    }

    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) {
        // Since A is [K x M], A^T[row, k] is equivalent to accessing A[k, row].
        // A[k, row] index is k * M + row.
        sum += A[k * M + row] * B[k * N + col];
    }
    
    C[row * N + col] = sum;
}

// ── Transposed B Matrix Multiplication Kernel ──
// Calculates: C = A * B^T
// A is [M x K], B is [N x K] (meaning B transpose is [K x N]), C is [M x N]
kernel void matmul_trans_b(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint M = dims.x;
    uint K = dims.y;
    uint N = dims.z;

    uint row = gid.y;
    uint col = gid.x;

    if (row >= M || col >= N) {
        return;
    }

    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) {
        // Since B is [N x K], B^T[k, col] is equivalent to accessing B[col, k].
        // B[col, k] index is col * K + k.
        sum += A[row * K + k] * B[col * K + k];
    }
    
    C[row * N + col] = sum;
}
