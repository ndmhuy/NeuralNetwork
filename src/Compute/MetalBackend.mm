#include "nn/Compute/MetalBackend.hpp"
#include "nn/Compute/CPUBackend.hpp"

// Prefer the shader blob embedded at build time; __has_include keeps this
// translation unit compilable outside the CMake build too.
#if __has_include("nn_metal_shaders.h")
#include "nn_metal_shaders.h"
#define NN_HAVE_EMBEDDED_METAL_SHADERS 1
#else
#define NN_HAVE_EMBEDDED_METAL_SHADERS 0
#endif
#include <Metal/Metal.h>
#include <Foundation/Foundation.h>
#include <stdexcept>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>

namespace nn {

struct MetalBackendImpl {
    id<MTLDevice> device;
    id<MTLCommandQueue> commandQueue;

    // Grow-only buffer pool for matmul.
    //
    // newBufferWithBytes allocates a fresh MTLBuffer on EVERY call. In a
    // training loop the same shapes recur thousands of times, so the allocation
    // is pure waste. These are reused and only reallocated when a larger one is
    // needed. See docs/OPTIMIZATION_NOTES.md, "Lesson 8".
    id<MTLBuffer> poolA = nil;
    id<MTLBuffer> poolB = nil;
    id<MTLBuffer> poolC = nil;

    // Returns a buffer of at least `bytes`, reallocating only on growth.
    id<MTLBuffer> pooled(id<MTLBuffer> __strong* slot, NSUInteger bytes) {
        if (*slot == nil || [*slot length] < bytes) {
            *slot = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        }
        return *slot;
    }
    id<MTLComputePipelineState> addPSO;
    id<MTLComputePipelineState> subPSO;
    id<MTLComputePipelineState> mulPSO;
    id<MTLComputePipelineState> divPSO;
    id<MTLComputePipelineState> scalarMulPSO;
    id<MTLComputePipelineState> scalarAddPSO;
    id<MTLComputePipelineState> matmulPSO;
    id<MTLComputePipelineState> matmulTransAPSO;
    id<MTLComputePipelineState> matmulTransBPSO;
    id<MTLComputePipelineState> sgdStepPSO;
    id<MTLComputePipelineState> adamStepPSO;
    id<MTLComputePipelineState> mseLossPSO;
    id<MTLComputePipelineState> mseLossGradPSO;
    id<MTLComputePipelineState> crossEntropyLossPSO;
    id<MTLComputePipelineState> crossEntropyLossGradPSO;
    id<MTLComputePipelineState> bnStatsPSO;
    id<MTLComputePipelineState> bnEvalStatsPSO;
    id<MTLComputePipelineState> bnForwardPSO;
    id<MTLComputePipelineState> bnBackwardStatsPSO;
    id<MTLComputePipelineState> bnBackwardGradPSO;
    id<MTLComputePipelineState> bnBackwardEvalGradPSO;
    
    // CPU fallback for unsupported operations
    CPUBackend cpuFallback;

    MetalBackendImpl() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            throw std::runtime_error("Metal is not supported on this device.");
        }
        commandQueue = [device newCommandQueue];

        NSError* error = nil;
        id<MTLLibrary> defaultLibrary = nil;

        // Shader source resolution, in order:
        //   1. the blob embedded at build time (CWD-independent, always current)
        //   2. .metal files on disk, searched relative to the working directory
        //   3. a precompiled default.metallib
        //
        // (2) alone used to be the only path, which meant running a binary from
        // any directory other than the repo root or build/ silently lost the GPU.
        std::string shaderSource = "";
        bool loadedSource = false;

#if NN_HAVE_EMBEDDED_METAL_SHADERS
        shaderSource = kEmbeddedMetalShaderSource;
        loadedSource = !shaderSource.empty();
#endif

        std::vector<std::string> shaderNames = {"matmul.metal", "ops.metal"};
        std::vector<std::string> searchPaths = {
            "src/Compute/",
            "../src/Compute/",
            "../../src/Compute/"
        };
        if (!loadedSource) {
        loadedSource = true;
        for (const auto& name : shaderNames) {
            bool found = false;
            for (const auto& path : searchPaths) {
                std::string fullPath = path + name;
                std::ifstream file(fullPath);
                if (file.is_open()) {
                    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
                    shaderSource += content + "\n";
                    found = true;
                    break;
                }
            }
            if (!found) {
                loadedSource = false;
                break;
            }
        }
        }  // end on-disk fallback

        if (loadedSource) {
            NSString* sourceNSString = [NSString stringWithUTF8String:shaderSource.c_str()];
            MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
            options.languageVersion = MTLLanguageVersion2_3;
            defaultLibrary = [device newLibraryWithSource:sourceNSString options:options error:&error];
            if (!defaultLibrary) {
                std::cerr << "Warning: Failed to compile Metal shaders from source at runtime: " 
                          << [[error localizedDescription] UTF8String] << std::endl;
            }
        }

        if (!defaultLibrary) {
            // Fallback to precompiled library if source files aren't found or compilation failed
            defaultLibrary = [device newDefaultLibrary];
        }

        if (!defaultLibrary) {
            throw std::runtime_error("Failed to find or compile the Metal library. Ensure .metal source files exist in src/Compute/ or default.metallib is built.");
        }

        auto loadPSO = [&](NSString* functionName) {
            id<MTLFunction> function = [defaultLibrary newFunctionWithName:functionName];
            if (!function) {
                throw std::runtime_error("Failed to find Metal function: " + std::string([functionName UTF8String]));
            }
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:function error:&error];
            if (!pso) {
                throw std::runtime_error("Failed to create pipeline state for: " + std::string([functionName UTF8String]));
            }
            return pso;
        };

        addPSO = loadPSO(@"add_arrays");
        subPSO = loadPSO(@"sub_arrays");
        mulPSO = loadPSO(@"mul_arrays");
        divPSO = loadPSO(@"div_arrays");
        scalarMulPSO = loadPSO(@"scalar_mul_array");
        scalarAddPSO = loadPSO(@"scalar_add_array");
        matmulPSO = loadPSO(@"matmul");
        matmulTransAPSO = loadPSO(@"matmul_trans_a");
        matmulTransBPSO = loadPSO(@"matmul_trans_b");
        sgdStepPSO = loadPSO(@"sgd_step");
        adamStepPSO = loadPSO(@"adam_step");
        mseLossPSO = loadPSO(@"mse_loss");
        mseLossGradPSO = loadPSO(@"mse_loss_grad");
        crossEntropyLossPSO = loadPSO(@"cross_entropy_loss");
        crossEntropyLossGradPSO = loadPSO(@"cross_entropy_loss_grad");
        bnStatsPSO = loadPSO(@"batch_norm_stats");
        bnEvalStatsPSO = loadPSO(@"batch_norm_eval_stats");
        bnForwardPSO = loadPSO(@"batch_norm_forward");
        bnBackwardStatsPSO = loadPSO(@"batch_norm_backward_stats");
        bnBackwardGradPSO = loadPSO(@"batch_norm_backward_grad");
        bnBackwardEvalGradPSO = loadPSO(@"batch_norm_backward_eval_grad");
    }

    // ── Execute Element-Wise Operations on GPU ──
    // Orchestrates buffer allocation, argument binding, thread grid configuration, and execution.
    void executeElementwise(id<MTLComputePipelineState> pso, const float* a, const float* b, float* out, int n) {
        // Fallback check: if the array size is small (< 65536 elements), the overhead of setting up
        // a GPU command (command buffer creation, buffer allocation, pipeline dispatch, and context switching)
        // is larger than the actual computation time. In these cases, it is faster to compute on the CPU.
        if (n < 65536) {
            auto sa = std::span<const float>(a, n);
            auto sb = std::span<const float>(b, n);
            auto so = std::span<float>(out, n);
            if (pso == addPSO) cpuFallback.add(sa, sb, so);
            else if (pso == subPSO) cpuFallback.sub(sa, sb, so);
            else if (pso == mulPSO) cpuFallback.mul(sa, sb, so);
            else if (pso == divPSO) cpuFallback.div(sa, sb, so);
            return;
        }

        // Objective-C Automatic Reference Counting (ARC) block to manage memory deallocations
        @autoreleasepool {
            // 1. Create a command buffer from the command queue (a list of commands for the GPU)
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            
            // 2. Create a compute command encoder to write commands into the command buffer
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            // 3. Set the compiled Compute Pipeline State (PSO) containing our shader code
            [computeEncoder setComputePipelineState:pso];

            // 4. Allocate GPU-accessible buffers.
            // MTLResourceStorageModeShared: unified memory mode (both CPU and GPU share the same physical memory space on Apple Silicon).
            // newBufferWithBytes: copies the data from CPU address 'a' into the newly allocated buffer.
            id<MTLBuffer> bufferA = [device newBufferWithBytes:a length:n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferB = [device newBufferWithBytes:b length:n * sizeof(float) options:MTLResourceStorageModeShared];
            // newBufferWithLength: allocates uninitialized memory space for the output buffer.
            id<MTLBuffer> bufferOut = [device newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];

            // 5. Bind the buffers to their respective indices in the shader [[buffer(index)]] attributes
            [computeEncoder setBuffer:bufferA offset:0 atIndex:0]; // Binds A to [[buffer(0)]]
            [computeEncoder setBuffer:bufferB offset:0 atIndex:1]; // Binds B to [[buffer(1)]]
            [computeEncoder setBuffer:bufferOut offset:0 atIndex:2]; // Binds out to [[buffer(2)]]
            // setBytes: copies small data (like scalars/constants) directly without allocating a separate MTLBuffer.
            [computeEncoder setBytes:&n length:sizeof(int) atIndex:3]; // Binds size n to [[buffer(3)]]

            // 6. Define thread layout (Threadgroup Size & Grid Size):
            // maxTotalThreadsPerThreadgroup: largest number of threads that can run in a single threadgroup (usually 512 or 1024).
            NSUInteger threadGroupSize = pso.maxTotalThreadsPerThreadgroup;
            if (threadGroupSize > (NSUInteger)n) threadGroupSize = n;
            
            // Threadgroup layout (1D: threadGroupSize x 1 x 1)
            MTLSize threadgroupSize = MTLSizeMake(threadGroupSize, 1, 1);
            // Grid layout (1D: rounded up to the nearest multiple of threadGroupSize)
            MTLSize gridSize = MTLSizeMake((n + threadGroupSize - 1) / threadGroupSize * threadGroupSize, 1, 1);

            // 7. Dispatch the threads to execute
            [computeEncoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
            
            // 8. Finalize command encoding
            [computeEncoder endEncoding];

            // 9. Submit the command buffer to the GPU command queue and wait synchronously for execution to finish
            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];
            
            // 10. Copy results from the unified shared output buffer back to the host array 'out'
            memcpy(out, [bufferOut contents], n * sizeof(float));
        }
    }

    // ── Execute Scalar Operations on GPU ──
    void executeScalar(id<MTLComputePipelineState> pso, const float* a, float s, float* out, int n) {
        if (n < 65536) {
            auto sa = std::span<const float>(a, n);
            auto so = std::span<float>(out, n);
            if (pso == scalarMulPSO) cpuFallback.scalarMul(sa, s, so);
            else if (pso == scalarAddPSO) cpuFallback.scalarAdd(sa, s, so);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:pso];

            id<MTLBuffer> bufferA = [device newBufferWithBytes:a length:n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferOut = [device newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];

            [computeEncoder setBuffer:bufferA offset:0 atIndex:0];
            [computeEncoder setBytes:&s length:sizeof(float) atIndex:1]; // Pass scalar to [[buffer(1)]]
            [computeEncoder setBuffer:bufferOut offset:0 atIndex:2];
            [computeEncoder setBytes:&n length:sizeof(int) atIndex:3];

            NSUInteger threadGroupSize = pso.maxTotalThreadsPerThreadgroup;
            if (threadGroupSize > (NSUInteger)n) threadGroupSize = n;
            MTLSize threadgroupSize = MTLSizeMake(threadGroupSize, 1, 1);
            MTLSize gridSize = MTLSizeMake((n + threadGroupSize - 1) / threadGroupSize * threadGroupSize, 1, 1);

            [computeEncoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];
            
            memcpy(out, [bufferOut contents], n * sizeof(float));
        }
    }

    void matmul(const float* A, const float* B, float* C, int M, int K, int N) {
        if (M * N * K < 65536) {
            cpuFallback.matmul(std::span<const float>(A, M * K), std::span<const float>(B, K * N), std::span<float>(C, M * N), M, K, N);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:matmulPSO];

            // Reuse pooled buffers rather than allocating three per call.
            const NSUInteger bytesA = (NSUInteger)M * K * sizeof(float);
            const NSUInteger bytesB = (NSUInteger)K * N * sizeof(float);
            const NSUInteger bytesC = (NSUInteger)M * N * sizeof(float);
            id<MTLBuffer> bufferA = pooled(&poolA, bytesA);
            id<MTLBuffer> bufferB = pooled(&poolB, bytesB);
            id<MTLBuffer> bufferC = pooled(&poolC, bytesC);
            memcpy([bufferA contents], A, bytesA);
            memcpy([bufferB contents], B, bytesB);

            [computeEncoder setBuffer:bufferA offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferB offset:0 atIndex:1];
            [computeEncoder setBuffer:bufferC offset:0 atIndex:2];

            uint32_t dims[3] = { (uint32_t)M, (uint32_t)K, (uint32_t)N };
            [computeEncoder setBytes:dims length:sizeof(dims) atIndex:3];

            // The register-tiled kernel has one threadgroup of 256 threads produce
            // a 64x64 tile of C, so the grid is counted in TILES, not elements.
            // dispatchThreadgroups (not dispatchThreads) because the kernel reads
            // threadgroup_position_in_grid and handles its own edge bounds.
            MTLSize threadgroupSize = MTLSizeMake(256, 1, 1);
            MTLSize gridSize = MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1);

            [computeEncoder dispatchThreadgroups:gridSize threadsPerThreadgroup:threadgroupSize];
            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            memcpy(C, [bufferC contents], M * N * sizeof(float));
        }
    }

    void matmulTransA(const float* A, const float* B, float* C, int M, int K, int N) {
        if (M * N * K < 65536) {
            cpuFallback.matmulTransA(std::span<const float>(A, K * M), std::span<const float>(B, K * N), std::span<float>(C, M * N), M, K, N);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:matmulTransAPSO];

            id<MTLBuffer> bufferA = [device newBufferWithBytes:A length:K * M * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferB = [device newBufferWithBytes:B length:K * N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferC = [device newBufferWithLength:M * N * sizeof(float) options:MTLResourceStorageModeShared];

            [computeEncoder setBuffer:bufferA offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferB offset:0 atIndex:1];
            [computeEncoder setBuffer:bufferC offset:0 atIndex:2];
            
            uint32_t dims[3] = { (uint32_t)M, (uint32_t)K, (uint32_t)N };
            [computeEncoder setBytes:dims length:sizeof(dims) atIndex:3];

            MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
            MTLSize gridSize = MTLSizeMake((N + 15) / 16 * 16, (M + 15) / 16 * 16, 1);

            [computeEncoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            memcpy(C, [bufferC contents], M * N * sizeof(float));
        }
    }

    void matmulTransB(const float* A, const float* B, float* C, int M, int K, int N) {
        if (M * N * K < 65536) {
            cpuFallback.matmulTransB(std::span<const float>(A, M * K), std::span<const float>(B, N * K), std::span<float>(C, M * N), M, K, N);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:matmulTransBPSO];

            id<MTLBuffer> bufferA = [device newBufferWithBytes:A length:M * K * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferB = [device newBufferWithBytes:B length:N * K * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferC = [device newBufferWithLength:M * N * sizeof(float) options:MTLResourceStorageModeShared];

            [computeEncoder setBuffer:bufferA offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferB offset:0 atIndex:1];
            [computeEncoder setBuffer:bufferC offset:0 atIndex:2];
            
            uint32_t dims[3] = { (uint32_t)M, (uint32_t)K, (uint32_t)N };
            [computeEncoder setBytes:dims length:sizeof(dims) atIndex:3];

            MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
            MTLSize gridSize = MTLSizeMake((N + 15) / 16 * 16, (M + 15) / 16 * 16, 1);

            [computeEncoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            memcpy(C, [bufferC contents], M * N * sizeof(float));
        }
    }

    void sgdStep(float* param, const float* grad, float* velocity, float lr, float momentum, int n) {
        if (n < 65536) {
            cpuFallback.sgdStep(std::span<float>(param, n), std::span<const float>(grad, n),
                                momentum > 0.0f ? std::span<float>(velocity, n) : std::span<float>(), lr, momentum);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:sgdStepPSO];

            id<MTLBuffer> bufferParam = [device newBufferWithBytes:param length:n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferGrad = [device newBufferWithBytes:grad length:n * sizeof(float) options:MTLResourceStorageModeShared];
            
            id<MTLBuffer> bufferVel = nil;
            if (momentum > 0.0f) {
                bufferVel = [device newBufferWithBytes:velocity length:n * sizeof(float) options:MTLResourceStorageModeShared];
            } else {
                bufferVel = [device newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
            }

            [computeEncoder setBuffer:bufferParam offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferGrad offset:0 atIndex:1];
            [computeEncoder setBuffer:bufferVel offset:0 atIndex:2];
            [computeEncoder setBytes:&lr length:sizeof(float) atIndex:3];
            [computeEncoder setBytes:&momentum length:sizeof(float) atIndex:4];
            uint uint_n = (uint)n;
            [computeEncoder setBytes:&uint_n length:sizeof(uint) atIndex:5];

            NSUInteger threadGroupSize = sgdStepPSO.maxTotalThreadsPerThreadgroup;
            if (threadGroupSize > (NSUInteger)n) threadGroupSize = n;
            MTLSize threadgroupSize = MTLSizeMake(threadGroupSize, 1, 1);
            MTLSize gridSize = MTLSizeMake((n + threadGroupSize - 1) / threadGroupSize * threadGroupSize, 1, 1);

            [computeEncoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            memcpy(param, [bufferParam contents], n * sizeof(float));
            if (momentum > 0.0f) {
                memcpy(velocity, [bufferVel contents], n * sizeof(float));
            }
        }
    }

    void adamStep(float* param, const float* grad, float* m, float* v,
                  float lr, float b1, float b2, float eps,
                  float bc1, float bc2, int n) {
        if (n < 65536) {
            cpuFallback.adamStep(std::span<float>(param, n), std::span<const float>(grad, n),
                                 std::span<float>(m, n), std::span<float>(v, n),
                                 lr, b1, b2, eps, bc1, bc2, n);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:adamStepPSO];

            id<MTLBuffer> bufferParam = [device newBufferWithBytes:param length:n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferGrad = [device newBufferWithBytes:grad length:n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferM = [device newBufferWithBytes:m length:n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferV = [device newBufferWithBytes:v length:n * sizeof(float) options:MTLResourceStorageModeShared];

            [computeEncoder setBuffer:bufferParam offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferGrad offset:0 atIndex:1];
            [computeEncoder setBuffer:bufferM offset:0 atIndex:2];
            [computeEncoder setBuffer:bufferV offset:0 atIndex:3];
            [computeEncoder setBytes:&lr length:sizeof(float) atIndex:4];
            [computeEncoder setBytes:&b1 length:sizeof(float) atIndex:5];
            [computeEncoder setBytes:&b2 length:sizeof(float) atIndex:6];
            [computeEncoder setBytes:&eps length:sizeof(float) atIndex:7];
            [computeEncoder setBytes:&bc1 length:sizeof(float) atIndex:8];
            [computeEncoder setBytes:&bc2 length:sizeof(float) atIndex:9];
            uint uint_n = (uint)n;
            [computeEncoder setBytes:&uint_n length:sizeof(uint) atIndex:10];

            NSUInteger threadGroupSize = adamStepPSO.maxTotalThreadsPerThreadgroup;
            if (threadGroupSize > (NSUInteger)n) threadGroupSize = n;
            MTLSize threadgroupSize = MTLSizeMake(threadGroupSize, 1, 1);
            MTLSize gridSize = MTLSizeMake((n + threadGroupSize - 1) / threadGroupSize * threadGroupSize, 1, 1);

            [computeEncoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            memcpy(param, [bufferParam contents], n * sizeof(float));
            memcpy(m, [bufferM contents], n * sizeof(float));
            memcpy(v, [bufferV contents], n * sizeof(float));
        }
    }

    void mseLoss(const float* pred, const float* target, float& loss, int N) {
        if (N < 65536) {
            cpuFallback.mseLoss(std::span<const float>(pred, N), std::span<const float>(target, N), loss, N);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:mseLossPSO];

            id<MTLBuffer> bufferPred = [device newBufferWithBytes:pred length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferTarget = [device newBufferWithBytes:target length:N * sizeof(float) options:MTLResourceStorageModeShared];
            
            uint zero = 0;
            id<MTLBuffer> bufferLoss = [device newBufferWithBytes:&zero length:sizeof(uint) options:MTLResourceStorageModeShared];

            [computeEncoder setBuffer:bufferPred offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferTarget offset:0 atIndex:1];
            [computeEncoder setBuffer:bufferLoss offset:0 atIndex:2];
            uint uint_n = (uint)N;
            [computeEncoder setBytes:&uint_n length:sizeof(uint) atIndex:3];

            NSUInteger threadGroupSize = mseLossPSO.maxTotalThreadsPerThreadgroup;
            if (threadGroupSize > (NSUInteger)N) threadGroupSize = N;
            MTLSize threadgroupSize = MTLSizeMake(threadGroupSize, 1, 1);
            MTLSize gridSize = MTLSizeMake((N + threadGroupSize - 1) / threadGroupSize * threadGroupSize, 1, 1);

            [computeEncoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            float sumVal = 0.0f;
            memcpy(&sumVal, [bufferLoss contents], sizeof(float));
            loss = sumVal / (2.0f * N);
        }
    }

    void mseLossGrad(const float* pred, const float* target, float* grad, int N) {
        if (N < 65536) {
            cpuFallback.mseLossGrad(std::span<const float>(pred, N), std::span<const float>(target, N), std::span<float>(grad, N), N);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:mseLossGradPSO];

            id<MTLBuffer> bufferPred = [device newBufferWithBytes:pred length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferTarget = [device newBufferWithBytes:target length:N * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferGrad = [device newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModeShared];

            [computeEncoder setBuffer:bufferPred offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferTarget offset:0 atIndex:1];
            [computeEncoder setBuffer:bufferGrad offset:0 atIndex:2];
            float invN = 1.0f / static_cast<float>(N);
            [computeEncoder setBytes:&invN length:sizeof(float) atIndex:3];
            uint uint_n = (uint)N;
            [computeEncoder setBytes:&uint_n length:sizeof(uint) atIndex:4];

            NSUInteger threadGroupSize = mseLossGradPSO.maxTotalThreadsPerThreadgroup;
            if (threadGroupSize > (NSUInteger)N) threadGroupSize = N;
            MTLSize threadgroupSize = MTLSizeMake(threadGroupSize, 1, 1);
            MTLSize gridSize = MTLSizeMake((N + threadGroupSize - 1) / threadGroupSize * threadGroupSize, 1, 1);

            [computeEncoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            memcpy(grad, [bufferGrad contents], N * sizeof(float));
        }
    }

    void crossEntropyLoss(const float* pred, const float* target, float& loss, int batchSize, int totalSize) {
        if (totalSize < 65536) {
            cpuFallback.crossEntropyLoss(std::span<const float>(pred, totalSize), std::span<const float>(target, totalSize), loss, batchSize);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:crossEntropyLossPSO];

            id<MTLBuffer> bufferPred = [device newBufferWithBytes:pred length:totalSize * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferTarget = [device newBufferWithBytes:target length:totalSize * sizeof(float) options:MTLResourceStorageModeShared];
            
            uint zero = 0;
            id<MTLBuffer> bufferLoss = [device newBufferWithBytes:&zero length:sizeof(uint) options:MTLResourceStorageModeShared];

            [computeEncoder setBuffer:bufferPred offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferTarget offset:0 atIndex:1];
            [computeEncoder setBuffer:bufferLoss offset:0 atIndex:2];
            float eps = 1e-7f;
            [computeEncoder setBytes:&eps length:sizeof(float) atIndex:3];
            uint uint_n = (uint)totalSize;
            [computeEncoder setBytes:&uint_n length:sizeof(uint) atIndex:4];

            NSUInteger threadGroupSize = crossEntropyLossPSO.maxTotalThreadsPerThreadgroup;
            if (threadGroupSize > (NSUInteger)totalSize) threadGroupSize = totalSize;
            MTLSize threadgroupSize = MTLSizeMake(threadGroupSize, 1, 1);
            MTLSize gridSize = MTLSizeMake((totalSize + threadGroupSize - 1) / threadGroupSize * threadGroupSize, 1, 1);

            [computeEncoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            float sumVal = 0.0f;
            memcpy(&sumVal, [bufferLoss contents], sizeof(float));
            loss = sumVal / batchSize;
        }
    }

    void crossEntropyLossGrad(const float* pred, const float* target, float* grad, int batchSize, int totalSize) {
        if (totalSize < 65536) {
            cpuFallback.crossEntropyLossGrad(std::span<const float>(pred, totalSize), std::span<const float>(target, totalSize), std::span<float>(grad, totalSize), batchSize);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:crossEntropyLossGradPSO];

            id<MTLBuffer> bufferPred = [device newBufferWithBytes:pred length:totalSize * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferTarget = [device newBufferWithBytes:target length:totalSize * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferGrad = [device newBufferWithLength:totalSize * sizeof(float) options:MTLResourceStorageModeShared];

            [computeEncoder setBuffer:bufferPred offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferTarget offset:0 atIndex:1];
            [computeEncoder setBuffer:bufferGrad offset:0 atIndex:2];
            float invB = 1.0f / static_cast<float>(batchSize);
            [computeEncoder setBytes:&invB length:sizeof(float) atIndex:3];
            float eps = 1e-7f;
            [computeEncoder setBytes:&eps length:sizeof(float) atIndex:4];
            uint uint_n = (uint)totalSize;
            [computeEncoder setBytes:&uint_n length:sizeof(uint) atIndex:5];

            NSUInteger threadGroupSize = crossEntropyLossGradPSO.maxTotalThreadsPerThreadgroup;
            if (threadGroupSize > (NSUInteger)totalSize) threadGroupSize = totalSize;
            MTLSize threadgroupSize = MTLSizeMake(threadGroupSize, 1, 1);
            MTLSize gridSize = MTLSizeMake((totalSize + threadGroupSize - 1) / threadGroupSize * threadGroupSize, 1, 1);

            [computeEncoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            memcpy(grad, [bufferGrad contents], totalSize * sizeof(float));
        }
    }

    void batchNormForward(const float* in, float* out,
                          float* mean, float* var,
                          float* xHat, float* stdInv,
                          const float* gamma, const float* beta,
                          float* runMean, float* runVar,
                          int batch, int features, float eps, float momentum,
                          bool training) {
        if (batch * features < 65536) {
            cpuFallback.batchNormForward(
                std::span<const float>(in, batch * features), std::span<float>(out, batch * features),
                std::span<float>(mean, features), std::span<float>(var, features),
                std::span<float>(xHat, batch * features), std::span<float>(stdInv, features),
                std::span<const float>(gamma, features), std::span<const float>(beta, features),
                std::span<float>(runMean, features), std::span<float>(runVar, features),
                batch, features, eps, momentum, training
            );
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            id<MTLBuffer> bufferIn = [device newBufferWithBytes:in length:batch * features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferOut = [device newBufferWithLength:batch * features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferGamma = [device newBufferWithBytes:gamma length:features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferBeta = [device newBufferWithBytes:beta length:features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferRunMean = [device newBufferWithBytes:runMean length:features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferRunVar = [device newBufferWithBytes:runVar length:features * sizeof(float) options:MTLResourceStorageModeShared];

            id<MTLBuffer> bufferMean = [device newBufferWithLength:features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferVar = [device newBufferWithLength:features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferStdInv = [device newBufferWithLength:features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferXHat = [device newBufferWithLength:batch * features * sizeof(float) options:MTLResourceStorageModeShared];

            uint uint_batch = (uint)batch;
            uint uint_features = (uint)features;

            if (training) {
                [computeEncoder setComputePipelineState:bnStatsPSO];
                [computeEncoder setBuffer:bufferIn offset:0 atIndex:0];
                [computeEncoder setBuffer:bufferMean offset:0 atIndex:1];
                [computeEncoder setBuffer:bufferVar offset:0 atIndex:2];
                [computeEncoder setBuffer:bufferStdInv offset:0 atIndex:3];
                [computeEncoder setBuffer:bufferRunMean offset:0 atIndex:4];
                [computeEncoder setBuffer:bufferRunVar offset:0 atIndex:5];
                [computeEncoder setBytes:&uint_batch length:sizeof(uint) atIndex:6];
                [computeEncoder setBytes:&uint_features length:sizeof(uint) atIndex:7];
                [computeEncoder setBytes:&eps length:sizeof(float) atIndex:8];
                [computeEncoder setBytes:&momentum length:sizeof(float) atIndex:9];

                MTLSize tgStats = MTLSizeMake(std::min(bnStatsPSO.maxTotalThreadsPerThreadgroup, (NSUInteger)features), 1, 1);
                MTLSize gridStats = MTLSizeMake(features, 1, 1);
                [computeEncoder dispatchThreads:gridStats threadsPerThreadgroup:tgStats];
            } else {
                [computeEncoder setComputePipelineState:bnEvalStatsPSO];
                [computeEncoder setBuffer:bufferRunVar offset:0 atIndex:0];
                [computeEncoder setBuffer:bufferStdInv offset:0 atIndex:1];
                [computeEncoder setBytes:&eps length:sizeof(float) atIndex:2];
                [computeEncoder setBytes:&uint_features length:sizeof(uint) atIndex:3];

                MTLSize tgStats = MTLSizeMake(std::min(bnEvalStatsPSO.maxTotalThreadsPerThreadgroup, (NSUInteger)features), 1, 1);
                MTLSize gridStats = MTLSizeMake(features, 1, 1);
                [computeEncoder dispatchThreads:gridStats threadsPerThreadgroup:tgStats];

                bufferMean = bufferRunMean;
            }

            [computeEncoder setComputePipelineState:bnForwardPSO];
            [computeEncoder setBuffer:bufferIn offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferOut offset:0 atIndex:1];
            [computeEncoder setBuffer:bufferMean offset:0 atIndex:2];
            [computeEncoder setBuffer:bufferStdInv offset:0 atIndex:3];
            [computeEncoder setBuffer:bufferXHat offset:0 atIndex:4];
            [computeEncoder setBuffer:bufferGamma offset:0 atIndex:5];
            [computeEncoder setBuffer:bufferBeta offset:0 atIndex:6];
            [computeEncoder setBytes:&uint_features length:sizeof(uint) atIndex:7];
            uint totalElements = batch * features;
            [computeEncoder setBytes:&totalElements length:sizeof(uint) atIndex:8];

            MTLSize tgFwd = MTLSizeMake(std::min(bnForwardPSO.maxTotalThreadsPerThreadgroup, (NSUInteger)totalElements), 1, 1);
            MTLSize gridFwd = MTLSizeMake(totalElements, 1, 1);
            [computeEncoder dispatchThreads:gridFwd threadsPerThreadgroup:tgFwd];
            
            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            memcpy(out, [bufferOut contents], batch * features * sizeof(float));
            if (training) {
                memcpy(mean, [bufferMean contents], features * sizeof(float));
                memcpy(var, [bufferVar contents], features * sizeof(float));
                memcpy(stdInv, [bufferStdInv contents], features * sizeof(float));
                memcpy(xHat, [bufferXHat contents], batch * features * sizeof(float));
                memcpy(runMean, [bufferRunMean contents], features * sizeof(float));
                memcpy(runVar, [bufferRunVar contents], features * sizeof(float));
            } else if (xHat) {
                memcpy(xHat, [bufferXHat contents], batch * features * sizeof(float));
            }
        }
    }

    void batchNormBackward(const float* gradOut, const float* xHat,
                           const float* gamma, const float* stdInv,
                           float* gradIn, float* dGamma, float* dBeta,
                           int batch, int features, bool training,
                           const float* runVar, float eps) {
        if (batch * features < 65536) {
            cpuFallback.batchNormBackward(
                std::span<const float>(gradOut, batch * features), std::span<const float>(xHat, batch * features),
                std::span<const float>(gamma, features), std::span<const float>(stdInv, features),
                std::span<float>(gradIn, batch * features), std::span<float>(dGamma, features),
                std::span<float>(dBeta, features), batch, features, training,
                std::span<const float>(runVar, features), eps
            );
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            id<MTLBuffer> bufferGradOut = [device newBufferWithBytes:gradOut length:batch * features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferXHat = [device newBufferWithBytes:xHat length:batch * features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferGamma = [device newBufferWithBytes:gamma length:features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferDGamma = [device newBufferWithLength:features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferDBeta = [device newBufferWithLength:features * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferGradIn = [device newBufferWithLength:batch * features * sizeof(float) options:MTLResourceStorageModeShared];

            uint uint_batch = (uint)batch;
            uint uint_features = (uint)features;

            [computeEncoder setComputePipelineState:bnBackwardStatsPSO];
            [computeEncoder setBuffer:bufferGradOut offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferXHat offset:0 atIndex:1];
            [computeEncoder setBuffer:bufferDGamma offset:0 atIndex:2];
            [computeEncoder setBuffer:bufferDBeta offset:0 atIndex:3];
            [computeEncoder setBytes:&uint_batch length:sizeof(uint) atIndex:4];
            [computeEncoder setBytes:&uint_features length:sizeof(uint) atIndex:5];

            MTLSize tgStats = MTLSizeMake(std::min(bnBackwardStatsPSO.maxTotalThreadsPerThreadgroup, (NSUInteger)features), 1, 1);
            MTLSize gridStats = MTLSizeMake(features, 1, 1);
            [computeEncoder dispatchThreads:gridStats threadsPerThreadgroup:tgStats];

            if (training) {
                id<MTLBuffer> bufferStdInv = [device newBufferWithBytes:stdInv length:features * sizeof(float) options:MTLResourceStorageModeShared];
                [computeEncoder setComputePipelineState:bnBackwardGradPSO];
                [computeEncoder setBuffer:bufferGradOut offset:0 atIndex:0];
                [computeEncoder setBuffer:bufferXHat offset:0 atIndex:1];
                [computeEncoder setBuffer:bufferGamma offset:0 atIndex:2];
                [computeEncoder setBuffer:bufferStdInv offset:0 atIndex:3];
                [computeEncoder setBuffer:bufferDGamma offset:0 atIndex:4];
                [computeEncoder setBuffer:bufferDBeta offset:0 atIndex:5];
                [computeEncoder setBuffer:bufferGradIn offset:0 atIndex:6];
                [computeEncoder setBytes:&uint_batch length:sizeof(uint) atIndex:7];
                [computeEncoder setBytes:&uint_features length:sizeof(uint) atIndex:8];
                uint totalElements = batch * features;
                [computeEncoder setBytes:&totalElements length:sizeof(uint) atIndex:9];

                MTLSize tgGrad = MTLSizeMake(std::min(bnBackwardGradPSO.maxTotalThreadsPerThreadgroup, (NSUInteger)totalElements), 1, 1);
                MTLSize gridGrad = MTLSizeMake(totalElements, 1, 1);
                [computeEncoder dispatchThreads:gridGrad threadsPerThreadgroup:tgGrad];
            } else {
                id<MTLBuffer> bufferRunVar = [device newBufferWithBytes:runVar length:features * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bufferStdInvVal = [device newBufferWithLength:features * sizeof(float) options:MTLResourceStorageModeShared];

                [computeEncoder setComputePipelineState:bnEvalStatsPSO];
                [computeEncoder setBuffer:bufferRunVar offset:0 atIndex:0];
                [computeEncoder setBuffer:bufferStdInvVal offset:0 atIndex:1];
                [computeEncoder setBytes:&eps length:sizeof(float) atIndex:2];
                [computeEncoder setBytes:&uint_features length:sizeof(uint) atIndex:3];

                MTLSize tgStatsEval = MTLSizeMake(std::min(bnEvalStatsPSO.maxTotalThreadsPerThreadgroup, (NSUInteger)features), 1, 1);
                MTLSize gridStatsEval = MTLSizeMake(features, 1, 1);
                [computeEncoder dispatchThreads:gridStatsEval threadsPerThreadgroup:tgStatsEval];

                [computeEncoder setComputePipelineState:bnBackwardEvalGradPSO];
                [computeEncoder setBuffer:bufferGradOut offset:0 atIndex:0];
                [computeEncoder setBuffer:bufferGamma offset:0 atIndex:1];
                [computeEncoder setBuffer:bufferStdInvVal offset:0 atIndex:2];
                [computeEncoder setBuffer:bufferGradIn offset:0 atIndex:3];
                [computeEncoder setBytes:&uint_features length:sizeof(uint) atIndex:4];
                uint totalElements = batch * features;
                [computeEncoder setBytes:&totalElements length:sizeof(uint) atIndex:5];

                MTLSize tgGrad = MTLSizeMake(std::min(bnBackwardEvalGradPSO.maxTotalThreadsPerThreadgroup, (NSUInteger)totalElements), 1, 1);
                MTLSize gridGrad = MTLSizeMake(totalElements, 1, 1);
                [computeEncoder dispatchThreads:gridGrad threadsPerThreadgroup:tgGrad];
            }

            [computeEncoder endEncoding];

            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            memcpy(gradIn, [bufferGradIn contents], batch * features * sizeof(float));
            memcpy(dGamma, [bufferDGamma contents], features * sizeof(float));
            memcpy(dBeta, [bufferDBeta contents], features * sizeof(float));
        }
    }
};

MetalBackend::MetalBackend() : impl_(std::make_unique<MetalBackendImpl>()) {}

MetalBackend::~MetalBackend() = default;

void MetalBackend::add(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    impl_->executeElementwise(impl_->addPSO, a.data(), b.data(), out.data(), a.size());
}

void MetalBackend::sub(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    impl_->executeElementwise(impl_->subPSO, a.data(), b.data(), out.data(), a.size());
}

void MetalBackend::mul(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    impl_->executeElementwise(impl_->mulPSO, a.data(), b.data(), out.data(), a.size());
}

void MetalBackend::div(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    impl_->executeElementwise(impl_->divPSO, a.data(), b.data(), out.data(), a.size());
}

void MetalBackend::scalarMul(std::span<const float> a, float s, std::span<float> out) {
    impl_->executeScalar(impl_->scalarMulPSO, a.data(), s, out.data(), a.size());
}

void MetalBackend::scalarAdd(std::span<const float> a, float s, std::span<float> out) {
    impl_->executeScalar(impl_->scalarAddPSO, a.data(), s, out.data(), a.size());
}

void MetalBackend::matmul(std::span<const float> A, std::span<const float> B, std::span<float> C, int M, int K, int N) {
    impl_->matmul(A.data(), B.data(), C.data(), M, K, N);
}

void MetalBackend::relu(std::span<const float> in, std::span<float> out) {
    // Fallback to CPU for now
    CPUBackend::instance().relu(in, out);
}

void MetalBackend::reluBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    CPUBackend::instance().reluBackward(in, gradOut, gradIn);
}

void MetalBackend::sigmoid(std::span<const float> in, std::span<float> out) {
    CPUBackend::instance().sigmoid(in, out);
}

void MetalBackend::sigmoidBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    CPUBackend::instance().sigmoidBackward(in, gradOut, gradIn);
}

void MetalBackend::tanh(std::span<const float> in, std::span<float> out) {
    CPUBackend::instance().tanh(in, out);
}

void MetalBackend::tanhBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    CPUBackend::instance().tanhBackward(in, gradOut, gradIn);
}

void MetalBackend::softmax(std::span<const float> in, std::span<float> out, int numClasses) {
    CPUBackend::instance().softmax(in, out, numClasses);
}

void MetalBackend::softmaxBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn, int numClasses) {
    CPUBackend::instance().softmaxBackward(in, gradOut, gradIn, numClasses);
}

void MetalBackend::leakyRelu(std::span<const float> in, std::span<float> out, float alpha) {
    CPUBackend::instance().leakyRelu(in, out, alpha);
}

void MetalBackend::leakyReluBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn, float alpha) {
    CPUBackend::instance().leakyReluBackward(in, gradOut, gradIn, alpha);
}

void MetalBackend::gelu(std::span<const float> in, std::span<float> out) {
    CPUBackend::instance().gelu(in, out);
}

void MetalBackend::geluBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    CPUBackend::instance().geluBackward(in, gradOut, gradIn);
}

void MetalBackend::silu(std::span<const float> in, std::span<float> out) {
    CPUBackend::instance().silu(in, out);
}

void MetalBackend::siluBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    CPUBackend::instance().siluBackward(in, gradOut, gradIn);
}

void MetalBackend::matmulTransA(std::span<const float> A, std::span<const float> B,
                                std::span<float> C, int M, int K, int N) {
    CPUBackend::instance().matmulTransA(A, B, C, M, K, N);
}

void MetalBackend::matmulTransB(std::span<const float> A, std::span<const float> B,
                                std::span<float> C, int M, int K, int N) {
    CPUBackend::instance().matmulTransB(A, B, C, M, K, N);
}

void MetalBackend::mseLoss(std::span<const float> pred, std::span<const float> target,
                           float& loss, int N) {
    CPUBackend::instance().mseLoss(pred, target, loss, N);
}

void MetalBackend::mseLossGrad(std::span<const float> pred, std::span<const float> target,
                               std::span<float> grad, int N) {
    CPUBackend::instance().mseLossGrad(pred, target, grad, N);
}

void MetalBackend::crossEntropyLoss(std::span<const float> pred, std::span<const float> target,
                                    float& loss, int batchSize) {
    CPUBackend::instance().crossEntropyLoss(pred, target, loss, batchSize);
}

void MetalBackend::crossEntropyLossGrad(std::span<const float> pred, std::span<const float> target,
                                        std::span<float> grad, int batchSize) {
    CPUBackend::instance().crossEntropyLossGrad(pred, target, grad, batchSize);
}

void MetalBackend::batchNormForward(std::span<const float> in, std::span<float> out,
                                    std::span<float> mean, std::span<float> var,
                                    std::span<float> xHat, std::span<float> stdInv,
                                    std::span<const float> gamma, std::span<const float> beta,
                                    std::span<float> runMean, std::span<float> runVar,
                                    int batch, int features, float eps, float momentum,
                                    bool training) {
    CPUBackend::instance().batchNormForward(in, out, mean, var, xHat, stdInv, gamma, beta, runMean, runVar, batch, features, eps, momentum, training);
}

void MetalBackend::batchNormBackward(std::span<const float> gradOut, std::span<const float> xHat,
                                     std::span<const float> gamma, std::span<const float> stdInv,
                                     std::span<float> gradIn, std::span<float> dGamma,
                                     std::span<float> dBeta, int batch, int features,
                                     bool training, std::span<const float> runVar, float eps) {
    CPUBackend::instance().batchNormBackward(gradOut, xHat, gamma, stdInv, gradIn, dGamma, dBeta, batch, features, training, runVar, eps);
}

void MetalBackend::sgdStep(std::span<float> param, std::span<const float> grad,
                           std::span<float> velocity, float lr, float momentum) {
    CPUBackend::instance().sgdStep(param, grad, velocity, lr, momentum);
}

void MetalBackend::adamStep(std::span<float> param, std::span<const float> grad,
                            std::span<float> m, std::span<float> v,
                            float lr, float b1, float b2, float eps,
                            float bc1, float bc2, int N) {
    CPUBackend::instance().adamStep(param, grad, m, v, lr, b1, b2, eps, bc1, bc2, N);
}

void MetalBackend::rmspropStep(std::span<float> param, std::span<const float> grad,
                               std::span<float> v, float lr, float alpha, float eps, int N) {
    CPUBackend::instance().rmspropStep(param, grad, v, lr, alpha, eps, N);
}

void MetalBackend::adamwStep(std::span<float> param, std::span<const float> grad,
                             std::span<float> m, std::span<float> v,
                             float lr, float b1, float b2, float eps,
                             float bc1, float bc2, float weightDecay, int N) {
    CPUBackend::instance().adamwStep(param, grad, m, v, lr, b1, b2, eps, bc1, bc2, weightDecay, N);
}

} // namespace nn
