#include <iostream>
#include <iomanip>
#include <chrono>
#include <vector>
#include <cmath>
#include <string>
#include "nn/Tensor/Tensor.hpp"
#include "nn/Tensor/Expression.hpp"
#include "nn/Core/Device.hpp"
#include "nn/Core/ThreadPool.hpp"

using namespace nn;

// Struct to hold benchmark results
struct BenchResult {
    double forwardMs;
    double backwardMs;
};

// Warmup function to wake up the thread pool and stabilize cache
void warmup(int size) {
    Tensor A({size});
    Tensor B({size});
    A.fill(1.0f);
    B.fill(2.0f);
    Tensor C = A.lazy() + B.lazy();
}

// ── BENCHMARK 1: (A + B) * (C - D) ──
BenchResult run_bench1_eager(int size) {
    Tensor A({size}), B({size}), C({size}), D({size});
    A.fill(1.5f); B.fill(2.5f); C.fill(5.0f); D.fill(2.0f);
    A.setRequiresGrad(true); B.setRequiresGrad(true);
    C.setRequiresGrad(true); D.setRequiresGrad(true);
    Tensor gradOutput({size});
    gradOutput.fill(1.0f);

    // Forward
    auto startF = std::chrono::high_resolution_clock::now();
    Tensor tmp1 = A + B;
    Tensor tmp2 = C - D;
    Tensor T = tmp1 * tmp2;
    auto endF = std::chrono::high_resolution_clock::now();

    // Backward
    auto startB = std::chrono::high_resolution_clock::now();
    T.backward(gradOutput);
    auto endB = std::chrono::high_resolution_clock::now();

    double fTime = std::chrono::duration<double, std::milli>(endF - startF).count();
    double bTime = std::chrono::duration<double, std::milli>(endB - startB).count();
    return {fTime, bTime};
}

BenchResult run_bench1_lazy(int size) {
    Tensor A({size}), B({size}), C({size}), D({size});
    A.fill(1.5f); B.fill(2.5f); C.fill(5.0f); D.fill(2.0f);
    A.setRequiresGrad(true); B.setRequiresGrad(true);
    C.setRequiresGrad(true); D.setRequiresGrad(true);
    Tensor gradOutput({size});
    gradOutput.fill(1.0f);

    // Forward
    auto startF = std::chrono::high_resolution_clock::now();
    Tensor T = (A.lazy() + B.lazy()) * (C.lazy() - D.lazy());
    auto endF = std::chrono::high_resolution_clock::now();

    // Backward
    auto startB = std::chrono::high_resolution_clock::now();
    T.backward(gradOutput);
    auto endB = std::chrono::high_resolution_clock::now();

    double fTime = std::chrono::duration<double, std::milli>(endF - startF).count();
    double bTime = std::chrono::duration<double, std::milli>(endB - startB).count();
    return {fTime, bTime};
}

// ── BENCHMARK 2: sin(A) + cos(B) * exp(C) ──
BenchResult run_bench2_eager(int size) {
    Tensor A({size}), B({size}), C({size});
    A.fill(0.5f); B.fill(0.2f); C.fill(-0.1f);
    A.setRequiresGrad(true); B.setRequiresGrad(true); C.setRequiresGrad(true);
    Tensor gradOutput({size});
    gradOutput.fill(1.0f);

    // Forward
    auto startF = std::chrono::high_resolution_clock::now();
    Tensor t1 = nn::sin(A);
    Tensor t2 = nn::cos(B);
    Tensor t3 = nn::exp(C);
    Tensor t4 = t2 * t3;
    Tensor T = t1 + t4;
    auto endF = std::chrono::high_resolution_clock::now();

    // Backward
    auto startB = std::chrono::high_resolution_clock::now();
    T.backward(gradOutput);
    auto endB = std::chrono::high_resolution_clock::now();

    double fTime = std::chrono::duration<double, std::milli>(endF - startF).count();
    double bTime = std::chrono::duration<double, std::milli>(endB - startB).count();
    return {fTime, bTime};
}

BenchResult run_bench2_lazy(int size) {
    Tensor A({size}), B({size}), C({size});
    A.fill(0.5f); B.fill(0.2f); C.fill(-0.1f);
    A.setRequiresGrad(true); B.setRequiresGrad(true); C.setRequiresGrad(true);
    Tensor gradOutput({size});
    gradOutput.fill(1.0f);

    // Forward
    auto startF = std::chrono::high_resolution_clock::now();
    Tensor T = nn::sin(A.lazy()) + nn::cos(B.lazy()) * nn::exp(C.lazy());
    auto endF = std::chrono::high_resolution_clock::now();

    // Backward
    auto startB = std::chrono::high_resolution_clock::now();
    T.backward(gradOutput);
    auto endB = std::chrono::high_resolution_clock::now();

    double fTime = std::chrono::duration<double, std::milli>(endF - startF).count();
    double bTime = std::chrono::duration<double, std::milli>(endB - startB).count();
    return {fTime, bTime};
}

// ── BENCHMARK 3: (A + B) * C / (D - E) + sin(F) ──
BenchResult run_bench3_eager(int size) {
    Tensor A({size}), B({size}), C({size}), D({size}), E({size}), F({size});
    A.fill(1.0f); B.fill(2.0f); C.fill(1.5f); D.fill(5.0f); E.fill(3.0f); F.fill(0.5f);
    A.setRequiresGrad(true); B.setRequiresGrad(true); C.setRequiresGrad(true);
    D.setRequiresGrad(true); E.setRequiresGrad(true); F.setRequiresGrad(true);
    Tensor gradOutput({size});
    gradOutput.fill(1.0f);

    // Forward
    auto startF = std::chrono::high_resolution_clock::now();
    Tensor t1 = A + B;
    Tensor t2 = t1 * C;
    Tensor t3 = D - E;
    Tensor t4 = t2 / t3;
    Tensor t5 = nn::sin(F);
    Tensor T = t4 + t5;
    auto endF = std::chrono::high_resolution_clock::now();

    // Backward
    auto startB = std::chrono::high_resolution_clock::now();
    T.backward(gradOutput);
    auto endB = std::chrono::high_resolution_clock::now();

    double fTime = std::chrono::duration<double, std::milli>(endF - startF).count();
    double bTime = std::chrono::duration<double, std::milli>(endB - startB).count();
    return {fTime, bTime};
}

BenchResult run_bench3_lazy(int size) {
    Tensor A({size}), B({size}), C({size}), D({size}), E({size}), F({size});
    A.fill(1.0f); B.fill(2.0f); C.fill(1.5f); D.fill(5.0f); E.fill(3.0f); F.fill(0.5f);
    A.setRequiresGrad(true); B.setRequiresGrad(true); C.setRequiresGrad(true);
    D.setRequiresGrad(true); E.setRequiresGrad(true); F.setRequiresGrad(true);
    Tensor gradOutput({size});
    gradOutput.fill(1.0f);

    // Forward
    auto startF = std::chrono::high_resolution_clock::now();
    Tensor T = (A.lazy() + B.lazy()) * C.lazy() / (D.lazy() - E.lazy()) + nn::sin(F.lazy());
    auto endF = std::chrono::high_resolution_clock::now();

    // Backward
    auto startB = std::chrono::high_resolution_clock::now();
    T.backward(gradOutput);
    auto endB = std::chrono::high_resolution_clock::now();

    double fTime = std::chrono::duration<double, std::milli>(endF - startF).count();
    double bTime = std::chrono::duration<double, std::milli>(endB - startB).count();
    return {fTime, bTime};
}

void printRow(const std::string& sizeStr, const std::string& type, double fTime, double bTime, double totalTime, double speedup = 1.0) {
    std::cout << "| " << std::setw(11) << sizeStr
              << " | " << std::setw(6) << type
              << " | " << std::setw(12) << std::fixed << std::setprecision(2) << fTime
              << " | " << std::setw(12) << bTime
              << " | " << std::setw(12) << totalTime
              << " | ";
    if (speedup > 1.001 || speedup < 0.999) {
        std::cout << std::setw(7) << std::fixed << std::setprecision(2) << speedup << "x";
    } else {
        std::cout << std::setw(7) << "1.00x";
    }
    std::cout << " |\n";
}

int main() {
    Device::setActive(Device::cpu());
    std::cout << "=========================================================================\n";
    std::cout << "              EAGER VS LAZY AUTOGRAD BENCHMARK HARNESS                   \n";
    std::cout << "=========================================================================\n";
    std::cout << "System: CPU (ARM NEON + ThreadPool)\n";
    std::cout << "Running warmup...\n";
    warmup(1000000);
    std::cout << "Warmup complete. Starting benchmarks.\n\n";

    std::vector<int> sizes = {100000, 1000000, 10000000};
    std::vector<std::string> sizeStrings = {"100k", "1M", "10M"};

    // ── Benchmark 1 ──
    std::cout << "### Test 1: Arithmetic Expression: (A + B) * (C - D)\n";
    std::cout << "| Tensor Size | Mode   | Forward (ms) | Backward (ms)| Total (ms)   | Speedup |\n";
    std::cout << "|-------------|--------|--------------|--------------|--------------|---------|\n";
    for (size_t i = 0; i < sizes.size(); ++i) {
        int sz = sizes[i];
        std::string sStr = sizeStrings[i];
        
        BenchResult eager = run_bench1_eager(sz);
        BenchResult lazy = run_bench1_lazy(sz);
        
        double eagerTotal = eager.forwardMs + eager.backwardMs;
        double lazyTotal = lazy.forwardMs + lazy.backwardMs;
        double speedup = eagerTotal / lazyTotal;

        printRow(sStr, "Eager", eager.forwardMs, eager.backwardMs, eagerTotal);
        printRow(sStr, "Lazy", lazy.forwardMs, lazy.backwardMs, lazyTotal, speedup);
    }
    std::cout << "\n";

    // ── Benchmark 2 ──
    std::cout << "### Test 2: Transcendental Mix: sin(A) + cos(B) * exp(C)\n";
    std::cout << "| Tensor Size | Mode   | Forward (ms) | Backward (ms)| Total (ms)   | Speedup |\n";
    std::cout << "|-------------|--------|--------------|--------------|--------------|---------|\n";
    for (size_t i = 0; i < sizes.size(); ++i) {
        int sz = sizes[i];
        std::string sStr = sizeStrings[i];
        
        BenchResult eager = run_bench2_eager(sz);
        BenchResult lazy = run_bench2_lazy(sz);
        
        double eagerTotal = eager.forwardMs + eager.backwardMs;
        double lazyTotal = lazy.forwardMs + lazy.backwardMs;
        double speedup = eagerTotal / lazyTotal;

        printRow(sStr, "Eager", eager.forwardMs, eager.backwardMs, eagerTotal);
        printRow(sStr, "Lazy", lazy.forwardMs, lazy.backwardMs, lazyTotal, speedup);
    }
    std::cout << "\n";

    // ── Benchmark 3 ──
    std::cout << "### Test 3: Complex Expression: (A + B) * C / (D - E) + sin(F)\n";
    std::cout << "| Tensor Size | Mode   | Forward (ms) | Backward (ms)| Total (ms)   | Speedup |\n";
    std::cout << "|-------------|--------|--------------|--------------|--------------|---------|\n";
    for (size_t i = 0; i < sizes.size(); ++i) {
        int sz = sizes[i];
        std::string sStr = sizeStrings[i];
        
        BenchResult eager = run_bench3_eager(sz);
        BenchResult lazy = run_bench3_lazy(sz);
        
        double eagerTotal = eager.forwardMs + eager.backwardMs;
        double lazyTotal = lazy.forwardMs + lazy.backwardMs;
        double speedup = eagerTotal / lazyTotal;

        printRow(sStr, "Eager", eager.forwardMs, eager.backwardMs, eagerTotal);
        printRow(sStr, "Lazy", lazy.forwardMs, lazy.backwardMs, lazyTotal, speedup);
    }
    std::cout << "=========================================================================\n";
    return 0;
}
