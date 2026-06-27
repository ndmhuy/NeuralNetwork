#include "nn/Compute/MetalBackend.hpp"
#include "nn/Compute/CPUBackend.hpp"
#include <Metal/Metal.h>
#include <Foundation/Foundation.h>
#include <stdexcept>
#include <iostream>

namespace nn {

struct MetalBackendImpl {
    id<MTLDevice> device;
    id<MTLCommandQueue> commandQueue;
    id<MTLComputePipelineState> addPSO;
    id<MTLComputePipelineState> subPSO;
    id<MTLComputePipelineState> mulPSO;
    id<MTLComputePipelineState> divPSO;
    id<MTLComputePipelineState> scalarMulPSO;
    id<MTLComputePipelineState> scalarAddPSO;
    id<MTLComputePipelineState> matmulPSO;
    
    // CPU fallback for unsupported operations
    CPUBackend cpuFallback;

    MetalBackendImpl() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            throw std::runtime_error("Metal is not supported on this device.");
        }
        commandQueue = [device newCommandQueue];

        NSError* error = nil;
        // In a real app we might load from a bundle, here we assume default.metallib is in the same directory or accessible
        id<MTLLibrary> defaultLibrary = [device newDefaultLibrary];
        if (!defaultLibrary) {
            throw std::runtime_error("Failed to find the default Metal library (default.metallib). Ensure it's built and placed next to the executable.");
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
    }

    void executeElementwise(id<MTLComputePipelineState> pso, const float* a, const float* b, float* out, int n) {
        if (n < 65536) {
            if (pso == addPSO) cpuFallback.add(a, b, out, n);
            else if (pso == subPSO) cpuFallback.sub(a, b, out, n);
            else if (pso == mulPSO) cpuFallback.mul(a, b, out, n);
            else if (pso == divPSO) cpuFallback.div(a, b, out, n);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:pso];

            id<MTLBuffer> bufferA = [device newBufferWithBytes:a length:n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferB = [device newBufferWithBytes:b length:n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferOut = [device newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];

            [computeEncoder setBuffer:bufferA offset:0 atIndex:0];
            [computeEncoder setBuffer:bufferB offset:0 atIndex:1];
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

    void executeScalar(id<MTLComputePipelineState> pso, const float* a, float s, float* out, int n) {
        if (n < 65536) {
            if (pso == scalarMulPSO) cpuFallback.scalarMul(a, s, out, n);
            else if (pso == scalarAddPSO) cpuFallback.scalarAdd(a, s, out, n);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:pso];

            id<MTLBuffer> bufferA = [device newBufferWithBytes:a length:n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufferOut = [device newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];

            [computeEncoder setBuffer:bufferA offset:0 atIndex:0];
            [computeEncoder setBytes:&s length:sizeof(float) atIndex:1];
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
            cpuFallback.matmul(A, B, C, M, K, N);
            return;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];

            [computeEncoder setComputePipelineState:matmulPSO];

            id<MTLBuffer> bufferA = [device newBufferWithBytes:A length:M * K * sizeof(float) options:MTLResourceStorageModeShared];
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
};

MetalBackend::MetalBackend() : impl_(std::make_unique<MetalBackendImpl>()) {}

MetalBackend::~MetalBackend() = default;

void MetalBackend::add(const float* a, const float* b, float* out, int n) {
    impl_->executeElementwise(impl_->addPSO, a, b, out, n);
}

void MetalBackend::sub(const float* a, const float* b, float* out, int n) {
    impl_->executeElementwise(impl_->subPSO, a, b, out, n);
}

void MetalBackend::mul(const float* a, const float* b, float* out, int n) {
    impl_->executeElementwise(impl_->mulPSO, a, b, out, n);
}

void MetalBackend::div(const float* a, const float* b, float* out, int n) {
    impl_->executeElementwise(impl_->divPSO, a, b, out, n);
}

void MetalBackend::scalarMul(const float* a, float s, float* out, int n) {
    impl_->executeScalar(impl_->scalarMulPSO, a, s, out, n);
}

void MetalBackend::scalarAdd(const float* a, float s, float* out, int n) {
    impl_->executeScalar(impl_->scalarAddPSO, a, s, out, n);
}

void MetalBackend::matmul(const float* A, const float* B, float* C, int M, int K, int N) {
    impl_->matmul(A, B, C, M, K, N);
}

void MetalBackend::applyFunc(const float* in, float* out, int n, std::function<float(float)> func) {
    impl_->cpuFallback.applyFunc(in, out, n, func);
}

} // namespace nn
