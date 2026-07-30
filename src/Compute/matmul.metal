#include <metal_stdlib>
using namespace metal;

// ── Matrix Multiplication Kernel (Row-Major) ──
// Calculates: C[M x N] = A[M x K] * B[K x N]
// This is a Compute Shader (Kernel) executed in parallel across a 2D grid of threads.
kernel void matmul(
    // device: Memory space indicating this buffer resides in global GPU memory (readable and writable).
    // const float*: Read-only input array.
    // [[buffer(0)]]: Binds this parameter to buffer index 0 set by the host (CPU).
    device const float* A [[buffer(0)]],
    
    // [[buffer(1)]]: Binds the second input matrix to buffer index 1.
    device const float* B [[buffer(1)]],
    
    // device float*: Output array. Binds to buffer index 2.
    device float* C [[buffer(2)]],
    
    // constant: Memory space optimized for read-only values that are identical for all threads.
    // [[buffer(3)]]: Binds the dimension parameters (M, K, N) to buffer index 3.
    constant uint3& dims [[buffer(3)]],
    
    // uint2: A 2-dimensional unsigned integer vector.
    // [[thread_position_in_grid]]: Metal attribute that automatically gives the thread's unique
    // global (x, y) coordinates inside the dispatched execution grid.
    uint2 gid [[thread_position_in_grid]]
) {
    // Unpack dimensions
    uint M = dims.x; // Number of rows in matrix A and C
    uint K = dims.y; // Number of columns in A, rows in B (dot product loop length)
    uint N = dims.z; // Number of columns in matrix B and C

    // Map the thread's grid position to matrix indices:
    // gid.y corresponds to the Row of C we are computing (0 to M-1)
    // gid.x corresponds to the Column of C we are computing (0 to N-1)
    uint row = gid.y;
    uint col = gid.x;

    // Boundary check: since the grid size is dispatched in multiples of threadgroup size,
    // some threads at the edges might fall outside the actual matrix dimensions.
    if (row >= M || col >= N) {
        return; // Guard clause: terminate thread safely if out of bounds
    }

    // Compute the dot product of A[row, :] and B[:, col]
    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) {
        // Flat 1D index mapping for 2D row-major matrices:
        // A[row, k] is at row * K + k
        // B[k, col] is at k * N + col
        sum += A[row * K + k] * B[k * N + col];
    }
    
    // Store result in the output matrix C at [row, col]
    C[row * N + col] = sum;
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
