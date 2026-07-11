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
            auto sa = std::span<const float>(a, n);
            auto sb = std::span<const float>(b, n);
            auto so = std::span<float>(out, n);
            if (pso == addPSO) cpuFallback.add(sa, sb, so);
            else if (pso == subPSO) cpuFallback.sub(sa, sb, so);
            else if (pso == mulPSO) cpuFallback.mul(sa, sb, so);
            else if (pso == divPSO) cpuFallback.div(sa, sb, so);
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
            cpuFallback.matmul(std::span<const float>(A, M * K), std::span<const float>(B, K * N), std::span<float>(C, M * N), M, K, N);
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

} // namespace nn
