#include "nn/Tensor/Tensor.hpp"
#include "nn/Core/Device.hpp"
#include "nn/Module/Sequential.hpp"
#include "nn/Module/Linear.hpp"
#include "nn/Module/Activation.hpp"
#include "nn/Module/Module.hpp"
#include "nn/Module/SequentialBuilder.hpp"
#include "nn/Module/ResidualBlock.hpp"
#include "nn/Module/BatchNorm.hpp"
#include "nn/Module/Dropout.hpp"
#include "nn/Optim/Adam.hpp"
#include "nn/Loss/MSELoss.hpp"
#include "nn/Autograd/NoGrad.hpp"

#include <iostream>
#include <iomanip>
#include <chrono>
#include <vector>
#include <random>
#include <memory>
#include <tuple>
#include <string>

using namespace nn;

// ── VAE Helper Classes ──

class KLDBackward : public GradFn {
public:
    KLDBackward(Tensor mu, Tensor logVar, float beta)
        : mu_(std::move(mu)), logVar_(std::move(logVar)), beta_(beta) {}

    std::string name() const override { return "KLDBackward"; }

    std::vector<Tensor> backward(const Tensor& gradOutput) override {
        float go = gradOutput.flat(0);
        int B = mu_.shape()[0];
        int N = mu_.size();

        Tensor gradMu(mu_.shape());
        Tensor gradLogVar(logVar_.shape());

        const float* muData = mu_.rawData();
        const float* lvData = logVar_.rawData();
        float* gMuData = gradMu.rawData();
        float* gLvData = gradLogVar.rawData();

        float factorMu = go * beta_ / static_cast<float>(B);
        float factorLv = go * beta_ / (2.0f * static_cast<float>(B));

        for (int i = 0; i < N; ++i) {
            gMuData[i] = muData[i] * factorMu;
            gLvData[i] = (std::exp(lvData[i]) - 1.0f) * factorLv;
        }

        return {gradMu, gradLogVar};
    }

    std::vector<Tensor> inputs() const override {
        return {mu_, logVar_};
    }

private:
    Tensor mu_;
    Tensor logVar_;
    float beta_;
};

Tensor computeKLDLoss(const Tensor& mu, const Tensor& logVar, float beta) {
    int B = mu.shape()[0];
    int N = mu.size();

    Tensor lossVal({1});
    float sumKLD = 0.0f;
    const float* muData = mu.rawData();
    const float* lvData = logVar.rawData();

    for (int i = 0; i < N; ++i) {
        float m = muData[i];
        float lv = lvData[i];
        sumKLD += -0.5f * (1.0f + lv - m * m - std::exp(lv));
    }

    lossVal.flat(0) = beta * sumKLD / static_cast<float>(B);

    if (GradMode::is_enabled() && (mu.requiresGrad() || logVar.requiresGrad())) {
        lossVal.setRequiresGrad(true);
        lossVal.setGradFn(std::make_shared<KLDBackward>(mu, logVar, beta));
    }

    return lossVal;
}

class VAE : public nn::Module {
public:
    VAE(int inputDim, int latentDim) {
        encoderCommon_ = nn::SequentialBuilder()
            .add<nn::Linear>(inputDim, 128)
            .add<nn::BatchNorm>(128)
            .add(nn::Activation::ReLU())
            .add<nn::Dropout>(0.2f)
            // 2x ResBlocks
            .add(std::make_unique<nn::ResidualBlock>(
                nn::SequentialBuilder()
                    .add<nn::Linear>(128, 128)
                    .add<nn::BatchNorm>(128)
                    .add(nn::Activation::ReLU())
                    .add<nn::Dropout>(0.2f)
                    .add<nn::Linear>(128, 128)
                    .add<nn::BatchNorm>(128)
                    .build()
            ))
            .add(nn::Activation::ReLU())
            .add(std::make_unique<nn::ResidualBlock>(
                nn::SequentialBuilder()
                    .add<nn::Linear>(128, 128)
                    .add<nn::BatchNorm>(128)
                    .add(nn::Activation::ReLU())
                    .add<nn::Dropout>(0.2f)
                    .add<nn::Linear>(128, 128)
                    .add<nn::BatchNorm>(128)
                    .build()
            ))
            .add(nn::Activation::ReLU())
            .add<nn::Linear>(128, 64)
            .add<nn::BatchNorm>(64)
            .add(nn::Activation::ReLU())
            .add<nn::Dropout>(0.2f)
            .build();

        fcMu_ = std::make_unique<nn::Linear>(64, latentDim);
        fcLogVar_ = std::make_unique<nn::Linear>(64, latentDim);

        decoder_ = nn::SequentialBuilder()
            .add<nn::Linear>(latentDim, 64)
            .add<nn::BatchNorm>(64)
            .add(nn::Activation::ReLU())
            .add<nn::Linear>(64, 128)
            .add<nn::BatchNorm>(128)
            .add(nn::Activation::ReLU())
            .add<nn::Linear>(128, inputDim)
            .add(nn::Activation::Sigmoid())
            .build();

        registerModule("encoderCommon", encoderCommon_.get());
        registerModule("fcMu", fcMu_.get());
        registerModule("fcLogVar", fcLogVar_.get());
        registerModule("decoder", decoder_.get());
    }

    std::tuple<nn::Tensor, nn::Tensor, nn::Tensor> forwardVAE(const nn::Tensor& input) {
        nn::Tensor h = encoderCommon_->forward(input);
        nn::Tensor mu = fcMu_->forward(h);
        nn::Tensor logVar = fcLogVar_->forward(h);

        nn::Tensor z;
        if (isTraining()) {
            nn::Tensor eps(mu.shape());
            static thread_local std::mt19937 rng{1337};
            std::normal_distribution<float> dist(0.0f, 1.0f);
            float* epsData = eps.rawData();
            for (int i = 0; i < eps.size(); ++i) {
                epsData[i] = dist(rng);
            }
            z = nn::Tensor(mu.shape());
            z = mu + exp(logVar * 0.5f) * eps;
        } else {
            z = mu;
        }

        nn::Tensor recon = decoder_->forward(z);
        return {recon, mu, logVar};
    }

    nn::Tensor forward(const nn::Tensor& input) override {
        auto [recon, mu, logVar] = forwardVAE(input);
        return recon;
    }

private:
    std::unique_ptr<nn::Sequential> encoderCommon_;
    std::unique_ptr<nn::Linear> fcMu_;
    std::unique_ptr<nn::Linear> fcLogVar_;
    std::unique_ptr<nn::Sequential> decoder_;
};

int main() {
    std::cout << "================================================================" << std::endl;
    std::cout << "       CS200 C++ Deep Learning — CPU vs GPU Benchmark Tool       " << std::endl;
    std::cout << "================================================================" << std::endl;

    // Warm up the systems
    std::cout << "Warming up systems..." << std::endl;
    {
        Device::setActive(Device::cpu());
        Tensor A({128, 128}), B({128, 128});
        A.fill(1.0f); B.fill(1.0f);
        auto C = matmul(A, B);
        
        Device::setActive(Device::metal());
        auto C_gpu = matmul(A, B);
    }
    std::cout << "Warmup complete. Running benchmarks...\n" << std::endl;

    // ───────────────── BENCHMARK 1: Matmul ─────────────────
    std::cout << "--- Benchmark 1: Matrix Multiplication (matmul) ---" << std::endl;
    std::cout << std::left << std::setw(15) << "Matrix Size" 
              << std::setw(20) << "CPU Time (ms)" 
              << std::setw(20) << "GPU Time (ms)" 
              << std::setw(15) << "Speedup" << std::endl;
    std::cout << "----------------------------------------------------------------" << std::endl;

    std::vector<int> sizes = {128, 256, 512, 1024};
    for (int size : sizes) {
        // CPU
        Device::setActive(Device::cpu());
        Tensor A({size, size}), B({size, size});
        A.fill(1.5f); B.fill(2.5f);
        int iters = (size >= 1024) ? 2 : 5;
        
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i) {
            Tensor C = matmul(A, B);
        }
        auto end = std::chrono::high_resolution_clock::now();
        double cpuTime = std::chrono::duration<double, std::milli>(end - start).count() / iters;

        // GPU
        Device::setActive(Device::metal());
        start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i) {
            Tensor C = matmul(A, B);
        }
        end = std::chrono::high_resolution_clock::now();
        double gpuTime = std::chrono::duration<double, std::milli>(end - start).count() / iters;

        double speedup = cpuTime / gpuTime;
        std::cout << std::left << std::setw(15) << (std::to_string(size) + " x " + std::to_string(size))
                  << std::setw(20) << std::fixed << std::setprecision(2) << cpuTime
                  << std::setw(20) << std::fixed << std::setprecision(2) << gpuTime
                  << std::fixed << std::setprecision(2) << speedup << "x" << std::endl;
    }
    std::cout << "----------------------------------------------------------------\n" << std::endl;

    // ───────────────── BENCHMARK 2: Full VAE Step ─────────────────
    std::cout << "--- Benchmark 2: Deep Residual VAE Model Step ---" << std::endl;
    std::cout << "Batch size: 512 | Input size: 784 | Latent dim: 16" << std::endl;
    std::cout << std::left << std::setw(15) << "Phase" 
              << std::setw(20) << "CPU Time (ms)" 
              << std::setw(20) << "GPU Time (ms)" 
              << std::setw(15) << "Speedup" << std::endl;
    std::cout << "----------------------------------------------------------------" << std::endl;

    // Initialize data
    Tensor X({512, 784});
    X.fill(0.5f);
    MSELoss criterion;
    float beta = 0.001f;

    // 1. CPU Run
    Device::setActive(Device::cpu());
    VAE modelCpu(784, 16);
    Adam optCpu(0.005f);
    
    // Warm up CPU model
    {
        auto [recon, mu, logVar] = modelCpu.forwardVAE(X);
        Tensor rLoss = criterion(recon, X);
        Tensor kLoss = computeKLDLoss(mu, logVar, beta);
        Tensor tLoss = rLoss + kLoss;
        tLoss.backward();
        optCpu.step(modelCpu.parameters());
    }

    int vaeIters = 3;
    
    // Forward + Loss (CPU)
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < vaeIters; ++i) {
        optCpu.zeroGrad(modelCpu.parameters());
        auto [recon, mu, logVar] = modelCpu.forwardVAE(X);
        Tensor rLoss = criterion(recon, X);
        Tensor kLoss = computeKLDLoss(mu, logVar, beta);
        Tensor tLoss = rLoss + kLoss;
    }
    auto end = std::chrono::high_resolution_clock::now();
    double cpuForward = std::chrono::duration<double, std::milli>(end - start).count() / vaeIters;

    // Backward + Step (CPU)
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < vaeIters; ++i) {
        optCpu.zeroGrad(modelCpu.parameters());
        auto [recon, mu, logVar] = modelCpu.forwardVAE(X);
        Tensor rLoss = criterion(recon, X);
        Tensor kLoss = computeKLDLoss(mu, logVar, beta);
        Tensor tLoss = rLoss + kLoss;
        tLoss.backward();
        optCpu.step(modelCpu.parameters());
    }
    end = std::chrono::high_resolution_clock::now();
    double cpuTotal = std::chrono::duration<double, std::milli>(end - start).count() / vaeIters;
    double cpuBackward = cpuTotal - cpuForward;

    // 2. GPU Run
    Device::setActive(Device::metal());
    VAE modelGpu(784, 16);
    Adam optGpu(0.005f);

    // Warm up GPU model
    {
        auto [recon, mu, logVar] = modelGpu.forwardVAE(X);
        Tensor rLoss = criterion(recon, X);
        Tensor kLoss = computeKLDLoss(mu, logVar, beta);
        Tensor tLoss = rLoss + kLoss;
        tLoss.backward();
        optGpu.step(modelGpu.parameters());
    }

    // Forward + Loss (GPU)
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < vaeIters; ++i) {
        optGpu.zeroGrad(modelGpu.parameters());
        auto [recon, mu, logVar] = modelGpu.forwardVAE(X);
        Tensor rLoss = criterion(recon, X);
        Tensor kLoss = computeKLDLoss(mu, logVar, beta);
        Tensor tLoss = rLoss + kLoss;
    }
    end = std::chrono::high_resolution_clock::now();
    double gpuForward = std::chrono::duration<double, std::milli>(end - start).count() / vaeIters;

    // Backward + Step (GPU)
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < vaeIters; ++i) {
        optGpu.zeroGrad(modelGpu.parameters());
        auto [recon, mu, logVar] = modelGpu.forwardVAE(X);
        Tensor rLoss = criterion(recon, X);
        Tensor kLoss = computeKLDLoss(mu, logVar, beta);
        Tensor tLoss = rLoss + kLoss;
        tLoss.backward();
        optGpu.step(modelGpu.parameters());
    }
    end = std::chrono::high_resolution_clock::now();
    double gpuTotal = std::chrono::duration<double, std::milli>(end - start).count() / vaeIters;
    double gpuBackward = gpuTotal - gpuForward;

    std::cout << std::left << std::setw(15) << "Forward + Loss"
              << std::setw(20) << std::fixed << std::setprecision(2) << cpuForward
              << std::setw(20) << std::fixed << std::setprecision(2) << gpuForward
              << std::fixed << std::setprecision(2) << (cpuForward / gpuForward) << "x" << std::endl;

    std::cout << std::left << std::setw(15) << "Backward + Opt"
              << std::setw(20) << std::fixed << std::setprecision(2) << cpuBackward
              << std::setw(20) << std::fixed << std::setprecision(2) << gpuBackward
              << std::fixed << std::setprecision(2) << (cpuBackward / gpuBackward) << "x" << std::endl;

    std::cout << std::left << std::setw(15) << "Total Step"
              << std::setw(20) << std::fixed << std::setprecision(2) << cpuTotal
              << std::setw(20) << std::fixed << std::setprecision(2) << gpuTotal
              << std::fixed << std::setprecision(2) << (cpuTotal / gpuTotal) << "x" << std::endl;

    std::cout << "----------------------------------------------------------------" << std::endl;

    return 0;
}
