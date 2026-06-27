#include <iostream>
#include <iomanip>
#include <cmath>
#include <random>
#include <vector>
#include "nn/Tensor/Tensor.hpp"
#include "nn/Tensor/Matrix.hpp"
#include "nn/Tensor/Vector.hpp"
#include "nn/Layers/Linear.hpp"
#include "nn/Layers/Activation.hpp"
#include "nn/Model/Sequential.hpp"
#include "nn/Optim/SGD.hpp"
#include "nn/Data/DataSample.hpp"
#include "nn/Data/DataLoader.hpp"

// ── Part 1: Smoke Tests ──
// These verify that the foundational components work correctly
// before we run the full training demo.

static bool runSmokeTests() {
    std::cout << "=== Part 1: Smoke Tests ===" << std::endl;
    std::cout << std::endl;
    bool allPassed = true;

    // ── Test 1: Tensor basics ──
    std::cout << "--- Test 1: Tensor Creation & Indexing ---" << std::endl;
    nn::Tensor t({2, 3});
    t({0, 0}) = 1.0f; t({0, 1}) = 2.0f; t({0, 2}) = 3.0f;
    t({1, 0}) = 4.0f; t({1, 1}) = 5.0f; t({1, 2}) = 6.0f;
    std::cout << "Tensor shape: [" << t.shape()[0] << " x " << t.shape()[1] << "]" << std::endl;
    std::cout << "t(0,1) = " << t({0, 1}) << " (expected: 2)" << std::endl;
    std::cout << "t(1,2) = " << t({1, 2}) << " (expected: 6)" << std::endl;
    if (t({0, 1}) != 2.0f || t({1, 2}) != 6.0f) allPassed = false;
    std::cout << std::endl;

    // ── Test 2: Element-wise operators ──
    std::cout << "--- Test 2: Element-wise Operators ---" << std::endl;
    nn::Tensor a({1.0f, 2.0f, 3.0f}, {3});
    nn::Tensor b({4.0f, 5.0f, 6.0f}, {3});
    nn::Tensor c = a + b;
    std::cout << "a + b = [" << c.flat(0) << ", " << c.flat(1) << ", " << c.flat(2)
              << "] (expected: [5, 7, 9])" << std::endl;

    nn::Tensor d = a * b;
    std::cout << "a * b = [" << d.flat(0) << ", " << d.flat(1) << ", " << d.flat(2)
              << "] (expected: [4, 10, 18])" << std::endl;
    if (c.flat(0) != 5.0f || d.flat(2) != 18.0f) allPassed = false;
    std::cout << std::endl;

    // ── Test 3: Matrix matmul ──
    std::cout << "--- Test 3: Matrix Multiplication ---" << std::endl;
    nn::Tensor A({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2});
    nn::Tensor B({5.0f, 6.0f, 7.0f, 8.0f}, {2, 2});
    nn::Tensor C = nn::matmul(A, B);
    std::cout << "A * B = [[" << C({0, 0}) << ", " << C({0, 1}) << "], ["
              << C({1, 0}) << ", " << C({1, 1}) << "]]" << std::endl;
    std::cout << "(expected: [[19, 22], [43, 50]])" << std::endl;
    if (C({0, 0}) != 19.0f || C({1, 1}) != 50.0f) allPassed = false;
    std::cout << std::endl;

    // ── Test 4: Matrix transpose (zero-copy) ──
    std::cout << "--- Test 4: Matrix Transpose (Zero-Copy) ---" << std::endl;
    nn::Matrix M(2, 3);
    M({0, 0}) = 1; M({0, 1}) = 2; M({0, 2}) = 3;
    M({1, 0}) = 4; M({1, 1}) = 5; M({1, 2}) = 6;
    nn::Matrix Mt = M.transpose();
    std::cout << "M^T shape: [" << Mt.rows() << " x " << Mt.cols() << "]" << std::endl;
    std::cout << "M^T(0,1) = " << Mt({0, 1}) << " (expected: 4)" << std::endl;
    std::cout << "M^T(2,0) = " << Mt({2, 0}) << " (expected: 3)" << std::endl;
    if (Mt({0, 1}) != 4.0f || Mt({2, 0}) != 3.0f) allPassed = false;
    std::cout << std::endl;

    // ── Test 5: Vector dot product ──
    std::cout << "--- Test 5: Vector Dot Product ---" << std::endl;
    nn::Vector v1({1.0f, 2.0f, 3.0f});
    nn::Vector v2({4.0f, 5.0f, 6.0f});
    float dotResult = nn::Vector::dot(v1, v2);
    std::cout << "v1 . v2 = " << dotResult << " (expected: 32)" << std::endl;
    if (dotResult != 32.0f) allPassed = false;
    std::cout << std::endl;

    // ── Test 6: Sequential model forward pass ──
    std::cout << "--- Test 6: Sequential Model Forward Pass ---" << std::endl;
    nn::Sequential testModel;
    testModel.add(std::make_unique<nn::Linear>(2, 4));
    testModel.add(nn::Activation::ReLU());
    testModel.add(std::make_unique<nn::Linear>(4, 1));

    nn::Tensor input({1.0f, 0.5f,  -1.0f, 2.0f,  0.3f, -0.7f}, {3, 2});
    nn::Tensor output = testModel.forward(input);
    std::cout << "Input shape:  [" << input.shape()[0] << " x " << input.shape()[1] << "]" << std::endl;
    std::cout << "Output shape: [" << output.shape()[0] << " x " << output.shape()[1] << "]" << std::endl;
    if (output.shape()[0] != 3 || output.shape()[1] != 1) allPassed = false;
    std::cout << std::endl;

    // ── Test 7: Backward pass ──
    std::cout << "--- Test 7: Backward Pass ---" << std::endl;
    nn::Tensor fakeGrad({1.0f, 1.0f, 1.0f}, {3, 1});
    nn::Tensor gradInput = testModel.backward(fakeGrad);
    std::cout << "Grad input shape: [" << gradInput.shape()[0] << " x "
              << gradInput.shape()[1] << "]" << std::endl;
    std::cout << "(Expected: [3 x 2] — same as input)" << std::endl;
    if (gradInput.shape()[0] != 3 || gradInput.shape()[1] != 2) allPassed = false;
    std::cout << std::endl;

    // ── Test 8: Parameters count ──
    std::cout << "--- Test 8: Model Parameters ---" << std::endl;
    auto params = testModel.parameters();
    std::cout << "Number of parameter tensors: " << params.size() << std::endl;
    int totalParams = 0;
    for (auto& [param, grad] : params) {
        totalParams += param->size();
    }
    std::cout << "Total trainable parameters: " << totalParams << std::endl;
    std::cout << "(Expected: 2*4 + 4 + 4*1 + 1 = 17)" << std::endl;
    if (totalParams != 17) allPassed = false;
    std::cout << std::endl;

    // ── Test 9: SGD optimizer step ──
    std::cout << "--- Test 9: SGD Optimizer Step ---" << std::endl;
    nn::Tensor w({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2});
    nn::Tensor g({0.1f, 0.2f, 0.3f, 0.4f}, {2, 2});
    nn::SGD sgdTest(0.01f);  // lr = 0.01
    std::vector<std::pair<nn::Tensor*, nn::Tensor*>> testParams = {{&w, &g}};
    sgdTest.step(testParams);
    // Expected: w = [1 - 0.01*0.1, 2 - 0.01*0.2, 3 - 0.01*0.3, 4 - 0.01*0.4]
    //         = [0.999, 1.998, 2.997, 3.996]
    std::cout << "w after step: [" << w.flat(0) << ", " << w.flat(1) << ", "
              << w.flat(2) << ", " << w.flat(3) << "]" << std::endl;
    std::cout << "(Expected: [0.999, 1.998, 2.997, 3.996])" << std::endl;
    if (std::abs(w.flat(0) - 0.999f) > 1e-5f) allPassed = false;
    std::cout << std::endl;

    // ── Test 10: DataLoader ──
    std::cout << "--- Test 10: DataLoader ---" << std::endl;
    std::vector<nn::DataSample> samples;
    for (int i = 0; i < 10; ++i) {
        float x = static_cast<float>(i);
        samples.emplace_back(nn::Tensor({x}, {1, 1}), nn::Tensor({x * x}, {1, 1}));
    }
    nn::DataLoader loader(samples, 3);
    std::cout << "Samples: " << loader.numSamples() << " (expected: 10)" << std::endl;
    std::cout << "Batches (size 3): " << loader.numBatches() << " (expected: 3)" << std::endl;
    auto batch0 = loader.getBatch(0);
    std::cout << "Batch 0 size: " << batch0.size() << " (expected: 3)" << std::endl;
    if (loader.numBatches() != 3 || batch0.size() != 3) allPassed = false;
    std::cout << std::endl;

    if (allPassed) {
        std::cout << "=== All smoke tests PASSED! ===" << std::endl;
    } else {
        std::cout << "=== Some smoke tests FAILED! ===" << std::endl;
    }
    return allPassed;
}

// ── Part 2: y = x² Regression Training Demo ──
// This is the C++ equivalent of the C# Perceptron Program.cs.
//
// C# original:
//   - 5000 samples of y = x² + noise, x in [-10, 10]
//   - Network: Linear(1, 32) → Tanh → Linear(32, 32) → Tanh → Linear(32, 1)
//   - SGD with lr implicit in the gradient scaling (diff/1000)
//   - 200 epochs, single-sample forward/backward, batch update every 1000 samples
//
// C++ version:
//   - Same architecture and data distribution
//   - Uses proper SGD optimizer with learning rate
//   - Mini-batch training for cleaner code and better convergence
//   - MSE loss computed manually (formal Loss class is Phase 3)

static void runTrainingDemo() {
    std::cout << "\n=== Part 2: y = x² Regression Training Demo ===" << std::endl;
    std::cout << "(Porting C# Perceptron Program.cs to C++)" << std::endl;
    std::cout << std::endl;

    // ── Step 1: Generate dataset ──
    // Same as C# DatasetLoader.LoadData(5000):
    //   x ~ Uniform(-10, 10)
    //   y = x² + noise,  noise ~ Uniform(-1, 1)
    const int numSamples = 5000;
    std::mt19937 gen(42);  // Fixed seed for reproducibility
    std::uniform_real_distribution<float> xDist(-10.0f, 10.0f);
    std::uniform_real_distribution<float> noiseDist(-1.0f, 1.0f);

    std::vector<nn::DataSample> samples;
    samples.reserve(numSamples);
    for (int i = 0; i < numSamples; ++i) {
        float x = xDist(gen);
        float y = x * x + noiseDist(gen);  // y = x² + noise
        // Features [1 x 1], Label [1 x 1] — 2D for matmul compatibility
        samples.emplace_back(nn::Tensor({x}, {1, 1}), nn::Tensor({y}, {1, 1}));
    }
    std::cout << "Generated " << numSamples << " samples of y = x^2 + noise" << std::endl;

    nn::DataLoader loader(samples, 32);  // Mini-batch size = 32
    std::cout << "DataLoader: " << loader.numBatches() << " batches of size 32" << std::endl;
    std::cout << std::endl;

    // ── Step 2: Build model ──
    // Same architecture as C# Program.cs:
    //   Linear(1, 32) → Tanh → Linear(32, 32) → Tanh → Linear(32, 1)
    nn::Sequential model;
    model.add(std::make_unique<nn::Linear>(1, 32));
    model.add(nn::Activation::Tanh());
    model.add(std::make_unique<nn::Linear>(32, 32));
    model.add(nn::Activation::Tanh());
    model.add(std::make_unique<nn::Linear>(32, 1));

    auto params = model.parameters();
    int totalParams = 0;
    for (auto& [p, g] : params) totalParams += p->size();
    std::cout << "Model: Linear(1,32) -> Tanh -> Linear(32,32) -> Tanh -> Linear(32,1)" << std::endl;
    std::cout << "Total trainable parameters: " << totalParams << std::endl;
    std::cout << std::endl;

    // ── Step 3: Training loop ──
    // SGD with learning rate 0.0001 (default from AGENTS.md)
    nn::SGD optimizer(0.0001f);
    const int maxEpochs = 200;
    float prevLoss = 1e30f;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Training for up to " << maxEpochs << " epochs..." << std::endl;
    std::cout << std::endl;

    for (int epoch = 1; epoch <= maxEpochs; ++epoch) {
        loader.shuffle();
        float epochLoss = 0.0f;

        for (int batch = 0; batch < loader.numBatches(); ++batch) {
            auto batchSamples = loader.getBatch(batch);
            int batchSize = static_cast<int>(batchSamples.size());

            // Build batch tensors: X [batchSize x 1], Y [batchSize x 1]
            nn::Tensor X({batchSize, 1});
            nn::Tensor Y({batchSize, 1});
            for (int s = 0; s < batchSize; ++s) {
                X({s, 0}) = batchSamples[s].features.flat(0);
                Y({s, 0}) = batchSamples[s].label.flat(0);
            }

            // Forward pass
            nn::Tensor yHat = model.forward(X);

            // MSE loss: L = (1/2N) * sum((yHat - Y)^2)
            nn::Tensor diff = yHat - Y;
            float batchLoss = 0.0f;
            for (int s = 0; s < batchSize; ++s) {
                float d = diff.flat(s);
                batchLoss += d * d;
            }
            batchLoss /= (2.0f * batchSize);
            epochLoss += batchLoss;

            // MSE gradient: dL/dYhat = (yHat - Y) / N
            nn::Tensor grad({batchSize, 1});
            for (int s = 0; s < batchSize; ++s) {
                grad({s, 0}) = diff.flat(s) / static_cast<float>(batchSize);
            }

            // Backward pass
            model.backward(grad);

            // Optimizer step
            optimizer.step(params);
            optimizer.zeroGrad(params);
        }

        epochLoss /= loader.numBatches();

        // Print every 10 epochs + first + last
        if (epoch <= 5 || epoch % 10 == 0 || epoch == maxEpochs) {
            std::cout << "  Epoch " << std::setw(3) << epoch
                      << " | MSE Loss: " << std::setw(10) << epochLoss << std::endl;
        }

        // Early stopping (similar to C# check: if prevLoss - loss < 0.01)
        if (epoch > 1 && std::abs(prevLoss - epochLoss) < 0.01f) {
            std::cout << "  (Early stopping — loss plateau at epoch " << epoch << ")" << std::endl;
            break;
        }
        prevLoss = epochLoss;
    }

    std::cout << std::endl;

    // ── Step 4: Test predictions ──
    std::cout << "=== Prediction Test ===" << std::endl;
    std::cout << std::setprecision(2);
    std::cout << std::setw(8) << "x"
              << std::setw(12) << "True y"
              << std::setw(12) << "Predicted"
              << std::setw(10) << "Error" << std::endl;
    std::cout << std::string(42, '-') << std::endl;

    float testMSE = 0.0f;
    float testValues[] = {-5.0f, -3.0f, -1.0f, 0.0f, 1.0f, 3.0f, 5.0f, 7.0f};
    for (float x : testValues) {
        float trueY = x * x;
        nn::Tensor xTensor({x}, {1, 1});
        nn::Tensor pred = model.forward(xTensor);
        float predY = pred.flat(0);
        float error = predY - trueY;
        testMSE += error * error;

        std::cout << std::setw(8) << x
                  << std::setw(12) << trueY
                  << std::setw(12) << predY
                  << std::setw(10) << error << std::endl;
    }
    testMSE /= 8.0f;
    std::cout << std::string(42, '-') << std::endl;
    std::cout << std::setprecision(4);
    std::cout << "Test MSE: " << testMSE << std::endl;
    std::cout << std::endl;
}

int main() {
    std::cout << "================================================================" << std::endl;
    std::cout << "   CS200 C++ Deep Learning Library — Phase 1 Demo" << std::endl;
    std::cout << "   Ported from C# Perceptron project" << std::endl;
    std::cout << "================================================================" << std::endl;
    std::cout << std::endl;

    if (!runSmokeTests()) {
        std::cerr << "Smoke tests failed! Aborting training demo." << std::endl;
        return 1;
    }
    std::cout << std::endl;

    runTrainingDemo();

    std::cout << "================================================================" << std::endl;
    std::cout << "   Phase 1 Complete — All systems operational" << std::endl;
    std::cout << "================================================================" << std::endl;
    return 0;
}
