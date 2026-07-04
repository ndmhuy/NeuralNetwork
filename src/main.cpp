#include <iostream>
#include <iomanip>
#include <cmath>
#include <random>
#include <vector>
#include <csignal>
#include <atomic>
#include <chrono>
#include <fstream>
#include "nn/Core/Device.hpp"
#include "nn/Tensor/Tensor.hpp"
#include "nn/Tensor/Matrix.hpp"
#include "nn/Tensor/Vector.hpp"
#include "nn/Module/Linear.hpp"
#include "nn/Module/Activation.hpp"
#include "nn/Module/Sequential.hpp"
#include "nn/Module/Dropout.hpp"
#include "nn/Module/BatchNorm.hpp"
#include "nn/Optim/SGD.hpp"
#include "nn/Data/DataSample.hpp"
#include "nn/Data/DataLoader.hpp"
#include "nn/Loss/MSELoss.hpp"
#include "nn/Loss/CrossEntropyLoss.hpp"
#include "nn/Autograd/NoGrad.hpp"

std::atomic<bool> g_stopTraining{false};
static void handleSigInt(int) {
    g_stopTraining = true;
    std::signal(SIGINT, SIG_DFL);  // Second Ctrl+C will kill immediately
}

static void printASCIIFunctionPlot(const std::string& title, const std::vector<float>& xs,
                                   const std::vector<float>& trueYs, const std::vector<float>& predYs) {
    const int height = 20;
    const int width = 60;
    std::vector<std::string> grid(height, std::string(width, ' '));

    // Find min/max values dynamically
    float minX = xs[0];
    float maxX = xs[0];
    float minY = trueYs[0];
    float maxY = trueYs[0];

    for (float x : xs) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
    }
    for (float y : trueYs) {
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
    }
    for (float y : predYs) {
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
    }

    // Add a small margin to Y-axis
    float yRange = maxY - minY;
    if (yRange == 0.0f) yRange = 1.0f;
    minY -= 0.05f * yRange;
    maxY += 0.05f * yRange;
    yRange = maxY - minY;

    // Plot true Ys and predicted Ys
    for (size_t i = 0; i < xs.size(); ++i) {
        float x = xs[i];
        float ty = trueYs[i];
        float py = predYs[i];

        // Map to grid coordinates
        int col = static_cast<int>((x - minX) / (maxX - minX) * (width - 1));

        int rowTrue = static_cast<int>((ty - minY) / yRange * (height - 1));
        rowTrue = height - 1 - rowTrue;  // Invert y-axis for terminal print (0 is top)

        int rowPred = static_cast<int>((py - minY) / yRange * (height - 1));
        rowPred = height - 1 - rowPred;

        if (col >= 0 && col < width) {
            if (rowTrue >= 0 && rowTrue < height) {
                grid[rowTrue][col] = '*';
            }
            if (rowPred >= 0 && rowPred < height) {
                if (grid[rowPred][col] == '*') {
                    grid[rowPred][col] = '@';  // Overlap
                } else if (grid[rowPred][col] == ' ') {
                    grid[rowPred][col] = 'x';
                }
            }
        }
    }

    // Print grid
    std::cout << "\n=== Console Function Plot (" << title << ") ===" << std::endl;
    std::cout << "Legend: '*' = True Curve, 'x' = Predicted, '@' = Overlap" << std::endl;
    std::cout << std::string(width + 12, '-') << std::endl;
    for (int r = 0; r < height; ++r) {
        // Print y-axis label for top, middle, bottom
        float val = maxY - (static_cast<float>(r) / (height - 1)) * yRange;
        std::cout << std::setw(8) << std::fixed << std::setprecision(1) << val << " | ";
        std::cout << grid[r] << std::endl;
    }
    std::cout << std::string(width + 12, '-') << std::endl;

    // Print x-axis labels
    std::cout << std::setw(8) << "" << "  " << std::fixed << std::setprecision(1) << minX
              << std::string(width / 2 - 5, ' ') << (minX + maxX) / 2.0f << std::string(width / 2 - 5, ' ') << maxX
              << std::endl;
    std::cout << std::endl;
}

// ── Temporary ResNet Layer for Experiment ──
class ResidualBlock : public nn::Module {
public:
    ResidualBlock(int inputDim, int outputDim)
        : inputDim_(inputDim), outputDim_(outputDim) {
        
        bn1_ = std::make_unique<nn::BatchNorm>(inputDim);
        act1_ = nn::Activation::ReLU();
        linear1_ = std::make_unique<nn::Linear>(inputDim, outputDim);
        
        bn2_ = std::make_unique<nn::BatchNorm>(outputDim);
        act2_ = nn::Activation::ReLU();
        linear2_ = std::make_unique<nn::Linear>(outputDim, outputDim);
        
        registerModule("bn1", bn1_.get());
        registerModule("act1", act1_.get());
        registerModule("linear1", linear1_.get());
        
        registerModule("bn2", bn2_.get());
        registerModule("act2", act2_.get());
        registerModule("linear2", linear2_.get());
        
        if (inputDim != outputDim) {
            projection_ = std::make_unique<nn::Linear>(inputDim, outputDim);
            registerModule("projection", projection_.get());
        }
    }
    
    nn::Tensor forward(const nn::Tensor& input) override {
        // Pre-Activation: BatchNorm -> ReLU -> Linear
        nn::Tensor out = bn1_->forward(input);
        out = act1_->forward(out);
        out = linear1_->forward(out);
        
        out = bn2_->forward(out);
        out = act2_->forward(out);
        out = linear2_->forward(out);
        
        nn::Tensor residual = input;
        if (projection_) {
            residual = projection_->forward(input);
        }
        
        // Skip connection (routes gradients automatically via autograd)
        return out + residual;
    }
    
private:
    int inputDim_;
    int outputDim_;
    std::unique_ptr<nn::BatchNorm> bn1_;
    std::unique_ptr<nn::Activation> act1_;
    std::unique_ptr<nn::Linear> linear1_;
    std::unique_ptr<nn::BatchNorm> bn2_;
    std::unique_ptr<nn::Activation> act2_;
    std::unique_ptr<nn::Linear> linear2_;
    std::unique_ptr<nn::Linear> projection_{nullptr};
};

// SimpleResidualBlock (Without BN) used specifically for autograd verification smoke testing
class SimpleResidualBlock : public nn::Module {
public:
    SimpleResidualBlock(int inputDim, int outputDim)
        : inputDim_(inputDim), outputDim_(outputDim) {
        
        linear1_ = std::make_unique<nn::Linear>(inputDim, outputDim);
        act1_ = nn::Activation::ReLU();
        linear2_ = std::make_unique<nn::Linear>(outputDim, outputDim);
        act2_ = nn::Activation::ReLU();
        
        registerModule("linear1", linear1_.get());
        registerModule("act1", act1_.get());
        registerModule("linear2", linear2_.get());
        registerModule("act2", act2_.get());
        
        if (inputDim != outputDim) {
            projection_ = std::make_unique<nn::Linear>(inputDim, outputDim);
            registerModule("projection", projection_.get());
        }
    }
    
    nn::Tensor forward(const nn::Tensor& input) override {
        nn::Tensor out = linear1_->forward(input);
        out = act1_->forward(out);
        out = linear2_->forward(out);
        
        nn::Tensor residual = input;
        if (projection_) {
            residual = projection_->forward(input);
        }
        
        return out + residual;
    }
    
private:
    int inputDim_;
    int outputDim_;
    std::unique_ptr<nn::Linear> linear1_;
    std::unique_ptr<nn::Activation> act1_;
    std::unique_ptr<nn::Linear> linear2_;
    std::unique_ptr<nn::Activation> act2_;
    std::unique_ptr<nn::Linear> projection_{nullptr};
};

static bool checkResidualBlockGradients() {
    std::cout << "--- Running Numerical Gradient Check on SimpleResidualBlock ---" << std::endl;
    // We instantiate a SimpleResidualBlock with dimension change (3 -> 4) to test projection path
    SimpleResidualBlock block(3, 4);
    
    // Setup inputs and targets with batch size 5 to avoid zero-gradient lock on batch size 2
    nn::Tensor input({
        1.0f, -0.5f, 0.2f,
        -0.8f, 0.4f, -0.1f,
        0.5f, -0.3f, 0.9f,
        -0.2f, 0.1f, -0.4f,
        0.7f, -0.8f, 0.3f
    }, {5, 3});
    
    nn::Tensor target({
        0.5f, -0.2f, 0.1f, 0.9f,
        -0.1f, 0.3f, 0.5f, -0.7f,
        0.2f, 0.8f, -0.4f, 0.1f,
        -0.5f, 0.2f, 0.9f, -0.3f,
        0.6f, -0.1f, 0.3f, 0.8f
    }, {5, 4});
    
    input.setRequiresGrad(true);
    
    // 1. Compute Analytical Gradients
    nn::MSELoss criterion;
    nn::Tensor output = block.forward(input);
    nn::Tensor loss = criterion(output, target);
    
    // Zero out gradients first (clean slate)
    auto params = block.parameters();
    for (auto* param : params) {
        if (param->grad()) param->grad()->fill(0.0f);
    }
    if (input.grad()) input.grad()->fill(0.0f);
    
    loss.backward();
    
    // 2. Numerical Gradient Check for each parameter
    float epsilon = 1e-4f;
    bool pass = true;
    
    for (size_t p = 0; p < params.size(); ++p) {
        nn::Tensor* param = params[p];
        std::shared_ptr<nn::Tensor> analyticalGrad = param->grad();
        if (!analyticalGrad) {
            std::cerr << "Error: Parameter " << p << " has no analytical gradient." << std::endl;
            return false;
        }
        
        nn::Tensor numericalGrad(param->shape());
        float* paramData = param->rawData();
        float* numGradData = numericalGrad.rawData();
        
        for (int i = 0; i < param->size(); ++i) {
            float orig = paramData[i];
            
            // L(w + eps)
            paramData[i] = orig + epsilon;
            nn::Tensor lossPlus;
            {
                nn::NoGrad guard;
                nn::Tensor outPlus = block.forward(input);
                lossPlus = criterion(outPlus, target);
            }
            
            // L(w - eps)
            paramData[i] = orig - epsilon;
            nn::Tensor lossMinus;
            {
                nn::NoGrad guard;
                nn::Tensor outMinus = block.forward(input);
                lossMinus = criterion(outMinus, target);
            }
            
            paramData[i] = orig;
            numGradData[i] = (lossPlus.flat(0) - lossMinus.flat(0)) / (2.0f * epsilon);
        }
        
        float maxError = 0.0f;
        const float* anaGradData = analyticalGrad->rawData();
        for (int i = 0; i < param->size(); ++i) {
            float ana = anaGradData[i];
            float num = numGradData[i];
            float err = std::abs(ana - num) / std::max(1e-7f, std::max(std::abs(ana), std::abs(num)));
            if (err > maxError) maxError = err;
        }
        
        std::cout << "  Param " << p << " size " << param->size() << " | Max relative error: " << maxError << std::endl;
        if (maxError > 5e-2f) {
            std::cerr << "  FAILED: Param " << p << " relative error too large!" << std::endl;
            pass = false;
        }
    }
    
    // Check input gradients
    std::shared_ptr<nn::Tensor> analyticalInputGrad = input.grad();
    if (analyticalInputGrad) {
        nn::Tensor numericalInputGrad(input.shape());
        float* inputData = input.rawData();
        float* numInputGradData = numericalInputGrad.rawData();
        for (int i = 0; i < input.size(); ++i) {
            float orig = inputData[i];
            
            inputData[i] = orig + epsilon;
            nn::Tensor lossPlus;
            {
                nn::NoGrad guard;
                nn::Tensor outPlus = block.forward(input);
                lossPlus = criterion(outPlus, target);
            }
            
            inputData[i] = orig - epsilon;
            nn::Tensor lossMinus;
            {
                nn::NoGrad guard;
                nn::Tensor outMinus = block.forward(input);
                lossMinus = criterion(outMinus, target);
            }
            
            inputData[i] = orig;
            numInputGradData[i] = (lossPlus.flat(0) - lossMinus.flat(0)) / (2.0f * epsilon);
        }
        
        float maxError = 0.0f;
        const float* anaInputGradData = analyticalInputGrad->rawData();
        for (int i = 0; i < input.size(); ++i) {
            float ana = anaInputGradData[i];
            float num = numInputGradData[i];
            float err = std::abs(ana - num) / std::max(1e-7f, std::max(std::abs(ana), std::abs(num)));
            if (err > maxError) maxError = err;
        }
        std::cout << "  Input Grad | Max relative error: " << maxError << std::endl;
        if (maxError > 5e-2f) {
            std::cerr << "  FAILED: Input relative error too large!" << std::endl;
            pass = false;
        }
    } else {
        std::cerr << "Error: Input has no analytical gradient." << std::endl;
        pass = false;
    }
    
    if (pass) {
        std::cout << "  SimpleResidualBlock Numerical Gradient Check PASSED!" << std::endl;
    }
    return pass;
}

static void runResNetRegressionDemo() {
    nn::Device::setActive(nn::Device::cpu());
    std::cout << "\n=== Part 3b: Complex 10-Variable ResNet Regression Demo ===" << std::endl;
    std::cout << "(Function: y = sin(x0) + cos(x1) + sqrt(|x2|) + (x3*x4)/100 + log(1+|x5|) + tanh(x6) + 0.1*x7 - "
                 "0.2*x8 + 0.01*x9^2)"
              << std::endl;
    std::cout << std::endl;

    // Run autograd check first
    if (!checkResidualBlockGradients()) {
        std::cerr << "ResNet Autograd verification failed!" << std::endl;
        return;
    }
    std::cout << std::endl;

    // ── Step 1: Generate dataset ──
    const int numSamples = 20000;
    std::mt19937 gen(1337);
    std::uniform_real_distribution<float> xDist(-100.0f, 100.0f);
    std::uniform_real_distribution<float> noiseDist(-0.1f, 0.1f);

    std::vector<nn::DataSample> samples;
    samples.reserve(numSamples);
    for (int i = 0; i < numSamples; ++i) {
        std::vector<float> x(10);
        for (int j = 0; j < 10; ++j) x[j] = xDist(gen);

        float y = std::sin(x[0]) + std::cos(x[1]) + std::sqrt(std::abs(x[2])) + (x[3] * x[4]) / 100.0f +
                  std::log(1.0f + std::abs(x[5])) + std::tanh(x[6]) + 0.1f * x[7] - 0.2f * x[8] + 0.01f * x[9] * x[9] +
                  noiseDist(gen);

        samples.emplace_back(nn::Tensor(x, {1, 10}), nn::Tensor({y}, {1, 1}));
    }
    std::cout << "Generated " << numSamples << " samples" << std::endl;

    nn::DataLoader loader(samples, 256);  // Mini-batch size = 256
    std::cout << "DataLoader: " << loader.numBatches() << " batches of size 256" << std::endl;
    // ── Step 2: Build deep ResNet model ──
    nn::Sequential model;
    model.add(std::make_unique<nn::Linear>(10, 128));
    model.add(std::make_unique<ResidualBlock>(128, 128));
    model.add(std::make_unique<ResidualBlock>(128, 128));
    model.add(std::make_unique<ResidualBlock>(128, 128));
    model.add(std::make_unique<ResidualBlock>(128, 128));
    model.add(std::make_unique<nn::BatchNorm>(128));
    model.add(nn::Activation::ReLU());
    model.add(std::make_unique<nn::Dropout>(0.1f));
    model.add(std::make_unique<nn::Linear>(128, 1));

    auto params = model.parameters();
    int totalParams = 0;
    for (nn::Tensor* p : params) totalParams += p->size();
    std::cout << "ResNet Architecture: Linear(10,128) -> 4x PreActResidualBlock(128,128) -> BatchNorm -> ReLU -> Dropout(0.1) -> Linear(128,1)" << std::endl;
    std::cout << "Total trainable parameters: " << totalParams << std::endl;
    std::cout << std::endl; std::cout << std::endl;

    // ── Step 3: Training loop ──
    nn::SGD optimizer(0.001f);
    nn::MSELoss criterion;
    const int maxEpochs = 50;
    float prevLoss = 1e30f;

    // Register signal handler
    g_stopTraining = false;
    std::signal(SIGINT, handleSigInt);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Training ResNet for up to " << maxEpochs << " epochs... (Press Ctrl+C to stop early)" << std::endl;
    std::cout << std::endl;

    for (int epoch = 1; epoch <= maxEpochs; ++epoch) {
        if (g_stopTraining) {
            std::cout << "  (Training interrupted by user at epoch " << epoch << ")" << std::endl;
            break;
        }

        loader.shuffle();
        float epochLoss = 0.0f;
        int batchesProcessed = 0;

        for (int batch = 0; batch < loader.numBatches(); ++batch) {
            if (g_stopTraining) break;
            auto batchSamples = loader.getBatch(batch);
            int batchSize = static_cast<int>(batchSamples.size());

            nn::Tensor X({batchSize, 10});
            nn::Tensor Y({batchSize, 1});
            for (int s = 0; s < batchSize; ++s) {
                for (int j = 0; j < 10; ++j) {
                    X({s, j}) = batchSamples[s].features.flat(j);
                }
                Y({s, 0}) = batchSamples[s].label.flat(0);
            }

            nn::Tensor yHat = model.forward(X);

            nn::Tensor loss = criterion(yHat, Y);
            epochLoss += loss.flat(0);

            loss.backward();
            optimizer.step(params);
            optimizer.zeroGrad(params);
            batchesProcessed++;
        }

        if (g_stopTraining) {
            std::cout << "  (Training interrupted by user at epoch " << epoch << ")" << std::endl;
            break;
        }

        if (batchesProcessed > 0) {
            epochLoss /= batchesProcessed;
        }

        std::cout << "  Epoch " << std::setw(3) << epoch << " | ResNet MSE Loss: " << std::setw(10) << epochLoss << std::endl;

        if (epoch > 5 && std::abs(prevLoss - epochLoss) < 0.0001f) {
            std::cout << "  (Early stopping — loss plateau at epoch " << epoch << ")" << std::endl;
            break;
        }
        prevLoss = epochLoss;
    }

    std::cout << std::endl;

    // ── Step 4: Test predictions ──
    model.eval();
    std::cout << "=== ResNet Prediction Test (Evaluation Mode) ===" << std::endl;
    std::cout << std::setprecision(2);
    std::cout << std::setw(15) << "True y" << std::setw(15) << "Predicted" << std::setw(12) << "Error" << std::endl;
    std::cout << std::string(45, '-') << std::endl;

    std::vector<std::vector<float>> testValues = {
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {10.0f, -10.0f, 50.0f, 20.0f, -30.0f, 5.0f, -2.0f, 15.0f, -15.0f, 10.0f},
        {-50.0f, 80.0f, 90.0f, -40.0f, 60.0f, 75.0f, 0.5f, -80.0f, 20.0f, -45.0f},
        {90.0f, -85.0f, 10.0f, 95.0f, 90.0f, -100.0f, -0.9f, 40.0f, -30.0f, 90.0f},
        {-99.0f, 99.0f, -99.0f, 99.0f, -99.0f, 99.0f, 1.0f, 99.0f, -99.0f, 99.0f},
        {33.0f, -44.0f, 22.0f, 11.0f, -55.0f, 8.0f, -0.1f, 66.0f, -77.0f, 12.0f},
        {-75.0f, -15.0f, 5.0f, 85.0f, 25.0f, 12.0f, 0.7f, -10.0f, 5.0f, -30.0f},
        {5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 0.0f, 5.0f, 5.0f, 5.0f},
        {-20.0f, 30.0f, 40.0f, -50.0f, 10.0f, 2.0f, -0.5f, 10.0f, -20.0f, 40.0f},
        {80.0f, 40.0f, 15.0f, -90.0f, -90.0f, 95.0f, 0.2f, -30.0f, 80.0f, -15.0f},
        {-5.0f, -5.0f, 1.0f, 2.0f, -2.0f, 0.0f, -0.8f, 100.0f, -100.0f, 50.0f},
        {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 0.1f, 7.0f, 8.0f, 9.0f}
    };

    std::vector<float> trueYVals;
    std::vector<float> predYVals;
    float sumTrueY = 0.0f;
    float testMSE = 0.0f;

    for (const auto& x : testValues) {
        float trueY = std::sin(x[0]) + std::cos(x[1]) + std::sqrt(std::abs(x[2])) + (x[3] * x[4]) / 100.0f +
                      std::log(1.0f + std::abs(x[5])) + std::tanh(x[6]) + 0.1f * x[7] - 0.2f * x[8] +
                      0.01f * x[9] * x[9];

        nn::Tensor xTensor(x, {1, 10});
        nn::Tensor pred = model.forward(xTensor);
        float predY = pred.flat(0);
        float error = predY - trueY;
        testMSE += error * error;

        trueYVals.push_back(trueY);
        predYVals.push_back(predY);
        sumTrueY += trueY;

        std::cout << std::setw(15) << trueY << std::setw(15) << predY << std::setw(12) << error << std::endl;
    }
    testMSE /= static_cast<float>(testValues.size());
    std::cout << std::string(45, '-') << std::endl;
    std::cout << std::setprecision(4);
    std::cout << "ResNet Test MSE: " << testMSE << std::endl;

    // R^2 and R calculation
    float meanTrueY = sumTrueY / static_cast<float>(testValues.size());
    float tss = 0.0f;
    float rss = 0.0f;
    for (size_t i = 0; i < testValues.size(); ++i) {
        float diff = trueYVals[i] - meanTrueY;
        tss += diff * diff;
        float err = predYVals[i] - trueYVals[i];
        rss += err * err;
    }
    float r2 = 1.0f - (rss / (tss + 1e-8f));
    float r_val = (r2 >= 0.0f) ? std::sqrt(r2) : 0.0f;
    std::cout << "ResNet Test R^2: " << r2 << std::endl;
    std::cout << "ResNet Test R (Correlation): " << r_val << std::endl;
    std::cout << std::endl;
}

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
    t({0, 0}) = 1.0f;
    t({0, 1}) = 2.0f;
    t({0, 2}) = 3.0f;
    t({1, 0}) = 4.0f;
    t({1, 1}) = 5.0f;
    t({1, 2}) = 6.0f;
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
    std::cout << "a + b = [" << c.flat(0) << ", " << c.flat(1) << ", " << c.flat(2) << "] (expected: [5, 7, 9])"
              << std::endl;

    nn::Tensor d = a * b;
    std::cout << "a * b = [" << d.flat(0) << ", " << d.flat(1) << ", " << d.flat(2) << "] (expected: [4, 10, 18])"
              << std::endl;
    if (c.flat(0) != 5.0f || d.flat(2) != 18.0f) allPassed = false;
    std::cout << std::endl;

    // ── Test 3: Matrix matmul ──
    std::cout << "--- Test 3: Matrix Multiplication ---" << std::endl;
    nn::Tensor A({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2});
    nn::Tensor B({5.0f, 6.0f, 7.0f, 8.0f}, {2, 2});
    nn::Tensor C = nn::matmul(A, B);
    std::cout << "A * B = [[" << C({0, 0}) << ", " << C({0, 1}) << "], [" << C({1, 0}) << ", " << C({1, 1}) << "]]"
              << std::endl;
    std::cout << "(expected: [[19, 22], [43, 50]])" << std::endl;
    if (C({0, 0}) != 19.0f || C({1, 1}) != 50.0f) allPassed = false;
    std::cout << std::endl;

    // ── Test 4: Matrix transpose (zero-copy) ──
    std::cout << "--- Test 4: Matrix Transpose (Zero-Copy) ---" << std::endl;
    nn::Matrix M(2, 3);
    M({0, 0}) = 1;
    M({0, 1}) = 2;
    M({0, 2}) = 3;
    M({1, 0}) = 4;
    M({1, 1}) = 5;
    M({1, 2}) = 6;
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

    nn::Tensor input({1.0f, 0.5f, -1.0f, 2.0f, 0.3f, -0.7f}, {3, 2});
    nn::Tensor output = testModel.forward(input);
    std::cout << "Input shape:  [" << input.shape()[0] << " x " << input.shape()[1] << "]" << std::endl;
    std::cout << "Output shape: [" << output.shape()[0] << " x " << output.shape()[1] << "]" << std::endl;
    if (output.shape()[0] != 3 || output.shape()[1] != 1) allPassed = false;
    std::cout << std::endl;

    // ── Test 7: Autograd backward pass via output tensor ──
    std::cout << "--- Test 7: Autograd Backward Pass ---" << std::endl;
    nn::Tensor fakeGrad({1.0f, 1.0f, 1.0f}, {3, 1});
    output.backward(fakeGrad);  // Backward through autograd graph, not model
    auto testParams2 = testModel.parameters();
    bool hasGrads = true;
    for (nn::Tensor* p : testParams2) {
        if (!p->grad()) { hasGrads = false; break; }
    }
    std::cout << "All parameters have gradients: " << (hasGrads ? "YES" : "NO") << std::endl;
    if (!hasGrads) allPassed = false;
    std::cout << std::endl;

    std::cout << "--- Test 8: Model Parameters ---" << std::endl;
    auto params = testModel.parameters();
    std::cout << "Number of parameter tensors: " << params.size() << std::endl;
    int totalParams = 0;
    for (nn::Tensor* param : params) {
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
    w.setRequiresGrad(true);
    w.setGrad(std::make_shared<nn::Tensor>(g));
    nn::SGD sgdTest(0.01f);  // lr = 0.01
    std::vector<nn::Tensor*> testParams = {&w};
    sgdTest.step(testParams);
    // Expected: w = [1 - 0.01*0.1, 2 - 0.01*0.2, 3 - 0.01*0.3, 4 - 0.01*0.4]
    //         = [0.999, 1.998, 2.997, 3.996]
    std::cout << "w after step: [" << w.flat(0) << ", " << w.flat(1) << ", " << w.flat(2) << ", " << w.flat(3) << "]"
              << std::endl;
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
    // ── Test 11: NoGrad RAII Guard ──
    std::cout << "--- Test 11: NoGrad RAII Guard ---" << std::endl;
    nn::Tensor t1({2.0f}, {1});
    nn::Tensor t2({3.0f}, {1});
    t1.setRequiresGrad(true);
    t2.setRequiresGrad(true);
    
    nn::Tensor eagerOut;
    {
        nn::NoGrad guard;
        eagerOut = t1 + t2;
    }
    
    std::cout << "Inside NoGrad, requiresGrad = " << (eagerOut.requiresGrad() ? "TRUE" : "FALSE") << " (expected: FALSE)" << std::endl;
    std::cout << "Inside NoGrad, gradFn = " << (eagerOut.gradFn() ? "SET" : "NULL") << " (expected: NULL)" << std::endl;
    if (eagerOut.requiresGrad() || eagerOut.gradFn() != nullptr) allPassed = false;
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
    std::cout << "\n=== Part 2: y = x·sin(0.1x²) Chirp Regression Training Demo ===" << std::endl;
    std::cout << "(Porting C# Perceptron Program.cs to C++ and expanding to highly oscillatory chirp wave in [-10, 10])"
              << std::endl;
    std::cout << std::endl;

    // ── Step 1: Generate dataset ──
    const int numSamples = 5000;
    std::mt19937 gen(42);  // Fixed seed for reproducibility
    std::uniform_real_distribution<float> xDist(-10.0f, 10.0f);
    std::uniform_real_distribution<float> noiseDist(-0.1f, 0.1f);  // Low noise to highlight functional fit

    std::vector<nn::DataSample> samples;
    samples.reserve(numSamples);
    for (int i = 0; i < numSamples; ++i) {
        float x = xDist(gen);
        float y = x * std::sin(0.1f * x * x) + noiseDist(gen);

        // Features [1 x 1], Label [1 x 1] — 2D for matmul compatibility
        samples.emplace_back(nn::Tensor({x}, {1, 1}), nn::Tensor({y}, {1, 1}));
    }
    std::cout << "Generated " << numSamples << " samples of y = x * sin(0.1x^2) + noise" << std::endl;

    // Shuffle the dataset first to ensure random partition
    std::mt19937 splitGen(1337);
    std::shuffle(samples.begin(), samples.end(), splitGen);

    // Split 80% train (4000 samples) and 20% validation (1000 samples)
    int trainSplit = static_cast<int>(numSamples * 0.8);
    std::vector<nn::DataSample> trainSamples(samples.begin(), samples.begin() + trainSplit);
    std::vector<nn::DataSample> valSamples(samples.begin() + trainSplit, samples.end());

    nn::DataLoader trainLoader(trainSamples, 32);  // Mini-batch size = 32
    nn::DataLoader valLoader(valSamples, 32);

    std::cout << "Training set:   " << trainSamples.size() << " samples (" << trainLoader.numBatches() << " batches)"
              << std::endl;
    std::cout << "Validation set: " << valSamples.size() << " samples (" << valLoader.numBatches() << " batches)"
              << std::endl;
    std::cout << std::endl;

    // ── Step 2: Build model ──
    // Linear(1, 32) -> Tanh -> Linear(32, 32) -> Tanh -> Linear(32, 32) -> Tanh -> Linear(32, 32) -> Tanh -> Linear(32,
    // 1)
    nn::Sequential model;
    model.add(std::make_unique<nn::Linear>(1, 32));
    model.add(nn::Activation::Tanh());
    model.add(std::make_unique<nn::Linear>(32, 32));
    model.add(nn::Activation::Tanh());
    model.add(std::make_unique<nn::Linear>(32, 32));
    model.add(nn::Activation::Tanh());
    model.add(std::make_unique<nn::Linear>(32, 32));
    model.add(nn::Activation::Tanh());
    model.add(std::make_unique<nn::Linear>(32, 1));

    auto params = model.parameters();
    int totalParams = 0;
    for (nn::Tensor* p : params) totalParams += p->size();
    std::cout << "Model: Linear(1,32) -> Tanh -> Linear(32,32) -> Tanh -> Linear(32,32) -> Tanh -> Linear(32,32) -> "
                 "Tanh -> Linear(32,1)"
              << std::endl;
    std::cout << "Total trainable parameters: " << totalParams << std::endl;
    std::cout << std::endl;

    // Open loss CSV file
    std::ofstream lossesFile("build/losses_1d.csv");
    if (!lossesFile.is_open()) {
        lossesFile.open("losses_1d.csv");
    }
    if (lossesFile.is_open()) {
        lossesFile << "epoch,train_loss,val_loss\n";
    }

    // ── Step 3: Training loop ──
    // SGD with learning rate 0.003 for rapid convergence
    nn::SGD optimizer(0.003f);
    nn::MSELoss criterion;
    const int maxEpochs = 200;
    float prevLoss = 1e30f;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Training for up to " << maxEpochs << " epochs..." << std::endl;
    std::cout << std::endl;

    for (int epoch = 1; epoch <= maxEpochs; ++epoch) {
        if (g_stopTraining) {
            std::cout << "  (Training interrupted by user at epoch " << epoch << ")" << std::endl;
            break;
        }

        trainLoader.shuffle();
        float epochLoss = 0.0f;
        int trainBatchesProcessed = 0;

        for (int batch = 0; batch < trainLoader.numBatches(); ++batch) {
            if (g_stopTraining) break;
            auto batchSamples = trainLoader.getBatch(batch);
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

            // MSE loss via autograd criterion
            nn::Tensor loss = criterion(yHat, Y);
            epochLoss += loss.flat(0);

            // Backward pass through autograd graph
            loss.backward();

            // Optimizer step
            optimizer.step(params);
            optimizer.zeroGrad(params);
            trainBatchesProcessed++;
        }

        if (g_stopTraining) {
            std::cout << "  (Training interrupted by user at epoch " << epoch << ")" << std::endl;
            break;
        }

        if (trainBatchesProcessed > 0) {
            epochLoss /= trainBatchesProcessed;
        }

        // Calculate Validation Loss
        float valLoss = 0.0f;
        int valBatchesProcessed = 0;
        for (int batch = 0; batch < valLoader.numBatches(); ++batch) {
            if (g_stopTraining) break;
            auto batchSamples = valLoader.getBatch(batch);
            int batchSize = static_cast<int>(batchSamples.size());

            nn::Tensor X({batchSize, 1});
            nn::Tensor Y({batchSize, 1});
            for (int s = 0; s < batchSize; ++s) {
                X({s, 0}) = batchSamples[s].features.flat(0);
                Y({s, 0}) = batchSamples[s].label.flat(0);
            }

            // Use NoGrad for validation
            nn::Tensor yHat;
            nn::Tensor loss;
            {
                nn::NoGrad guard;
                yHat = model.forward(X);
                loss = criterion(yHat, Y);
            }
            valLoss += loss.flat(0);
            valBatchesProcessed++;
        }

        if (g_stopTraining) {
            std::cout << "  (Training interrupted by user at epoch " << epoch << ")" << std::endl;
            break;
        }

        if (valBatchesProcessed > 0) {
            valLoss /= valBatchesProcessed;
        }

        // Write to CSV
        if (lossesFile.is_open()) {
            lossesFile << epoch << "," << epochLoss << "," << valLoss << "\n";
        }

        // Print every 50 epochs + first + last
        if (epoch <= 5 || epoch % 50 == 0 || epoch == maxEpochs) {
            std::cout << "  Epoch " << std::setw(3) << epoch << " | Train MSE: " << std::setw(10) << epochLoss
                      << " | Val MSE: " << std::setw(10) << valLoss << std::endl;
        }

        // Early stopping with tight threshold to enable high frequency convergence
        if (epoch > 1 && std::abs(prevLoss - epochLoss) < 0.000005f) {
            std::cout << "  (Early stopping — loss plateau at epoch " << epoch << ")" << std::endl;
            break;
        }
        prevLoss = epochLoss;
    }

    if (lossesFile.is_open()) {
        lossesFile.close();
    }
    std::cout << std::endl;

    // ── Step 4: Test predictions ──
    std::cout << "=== Prediction Test ===" << std::endl;
    std::cout << std::setprecision(2);
    std::cout << std::setw(8) << "x" << std::setw(12) << "True y" << std::setw(12) << "Predicted" << std::setw(10)
              << "Error" << std::endl;
    std::cout << std::string(42, '-') << std::endl;

    float testMSE = 0.0f;
    float testValues[] = {-9.0f, -6.0f, -3.0f, -1.0f, 0.0f, 1.0f, 3.0f, 6.0f, 9.0f};
    for (float x : testValues) {
        float trueY = x * std::sin(0.1f * x * x);

        nn::Tensor xTensor({x}, {1, 1});
        nn::Tensor pred = model.forward(xTensor);
        float predY = pred.flat(0);
        float error = predY - trueY;
        testMSE += error * error;

        std::cout << std::setw(8) << x << std::setw(12) << trueY << std::setw(12) << predY << std::setw(10) << error
                  << std::endl;
    }
    testMSE /= 9.0f;
    std::cout << std::string(42, '-') << std::endl;
    std::cout << std::setprecision(4);
    std::cout << "Test MSE: " << testMSE << std::endl;
    std::cout << std::endl;

    // Generate predictions grid for plot
    std::ofstream predFile("build/predictions_1d.csv");
    if (!predFile.is_open()) {
        predFile.open("predictions_1d.csv");
    }
    if (predFile.is_open()) {
        predFile << "x,true_y (x*sin(0.1x^2)),pred_y\n";
        std::vector<float> gridXs;
        std::vector<float> trueYs;
        std::vector<float> predYs;

        // Generate 100 points between -10.0 and 10.0
        for (int i = 0; i <= 100; ++i) {
            float x = -10.0f + 20.0f * static_cast<float>(i) / 100.0f;
            float trueY = x * std::sin(0.1f * x * x);

            nn::Tensor xTensor({x}, {1, 1});
            nn::Tensor pred = model.forward(xTensor);
            float predY = pred.flat(0);

            gridXs.push_back(x);
            trueYs.push_back(trueY);
            predYs.push_back(predY);

            predFile << x << "," << trueY << "," << predY << "\n";
        }
        predFile.close();

        // Print ASCII console plot!
        printASCIIFunctionPlot("y = x * sin(0.1x^2)", gridXs, trueYs, predYs);
    }
}

static void runComplexRegressionDemo() {
    // nn::Device::setActive(nn::Device::metal());
    nn::Device::setActive(nn::Device::cpu());
    std::cout << "\n=== Part 3: Complex 10-Variable Regression Demo ===" << std::endl;
    std::cout << "(Function: y = sin(x0) + cos(x1) + sqrt(|x2|) + (x3*x4)/100 + log(1+|x5|) + tanh(x6) + 0.1*x7 - "
                 "0.2*x8 + 0.01*x9^2)"
              << std::endl;
    std::cout << std::endl;

    // ── Step 1: Generate dataset ──
    const int numSamples = 20000;
    std::mt19937 gen(1337);
    std::uniform_real_distribution<float> xDist(-100.0f, 100.0f);
    std::uniform_real_distribution<float> noiseDist(-0.1f, 0.1f);

    std::vector<nn::DataSample> samples;
    samples.reserve(numSamples);
    for (int i = 0; i < numSamples; ++i) {
        std::vector<float> x(10);
        for (int j = 0; j < 10; ++j) x[j] = xDist(gen);

        float y = std::sin(x[0]) + std::cos(x[1]) + std::sqrt(std::abs(x[2])) + (x[3] * x[4]) / 100.0f +
                  std::log(1.0f + std::abs(x[5])) + std::tanh(x[6]) + 0.1f * x[7] - 0.2f * x[8] + 0.01f * x[9] * x[9] +
                  noiseDist(gen);

        samples.emplace_back(nn::Tensor(x, {1, 10}), nn::Tensor({y}, {1, 1}));
    }
    std::cout << "Generated " << numSamples << " samples" << std::endl;

    nn::DataLoader loader(samples, 256);  // Mini-batch size = 256
    std::cout << "DataLoader: " << loader.numBatches() << " batches of size 256" << std::endl;
    std::cout << std::endl;

    // ── Step 2: Build model ──
    nn::Sequential model;
    model.add(std::make_unique<nn::Linear>(10, 128));
    model.add(std::make_unique<nn::BatchNorm>(128));
    model.add(nn::Activation::ReLU());
    model.add(std::make_unique<nn::Dropout>(0.1f));

    model.add(std::make_unique<nn::Linear>(128, 256));
    model.add(std::make_unique<nn::BatchNorm>(256));
    model.add(nn::Activation::Tanh());
    model.add(std::make_unique<nn::Dropout>(0.1f));

    model.add(std::make_unique<nn::Linear>(256, 128));
    model.add(std::make_unique<nn::BatchNorm>(128));
    model.add(nn::Activation::ReLU());
    model.add(std::make_unique<nn::Dropout>(0.1f));

    model.add(std::make_unique<nn::Linear>(128, 1));

    auto params = model.parameters();
    int totalParams = 0;
    for (nn::Tensor* p : params) totalParams += p->size();
    std::cout << "Model Architecture: Linear(10,128) -> BatchNorm(128) -> ReLU -> Dropout(0.1) -> Linear(128,256) -> BatchNorm(256) -> Tanh -> Dropout(0.1) -> Linear(256,128) -> BatchNorm(128) -> ReLU -> Dropout(0.1) -> Linear(128,1)"
              << std::endl;
    std::cout << "Total trainable parameters: " << totalParams << std::endl;
    std::cout << std::endl;

    // ── Step 3: Training loop ──
    nn::SGD optimizer(0.00001f);
    nn::MSELoss criterion;
    const int maxEpochs = 50;
    float prevLoss = 1e30f;

    // Register signal handler
    g_stopTraining = false;
    std::signal(SIGINT, handleSigInt);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Training for up to " << maxEpochs << " epochs... (Press Ctrl+C to stop early)" << std::endl;
    std::cout << std::endl;

    for (int epoch = 1; epoch <= maxEpochs; ++epoch) {
        if (g_stopTraining) {
            std::cout << "  (Training interrupted by user at epoch " << epoch << ")" << std::endl;
            break;
        }

        loader.shuffle();
        float epochLoss = 0.0f;
        int batchesProcessed = 0;

        for (int batch = 0; batch < loader.numBatches(); ++batch) {
            if (g_stopTraining) break;
            auto batchSamples = loader.getBatch(batch);
            int batchSize = static_cast<int>(batchSamples.size());

            nn::Tensor X({batchSize, 10});
            nn::Tensor Y({batchSize, 1});
            for (int s = 0; s < batchSize; ++s) {
                for (int j = 0; j < 10; ++j) {
                    X({s, j}) = batchSamples[s].features.flat(j);
                }
                Y({s, 0}) = batchSamples[s].label.flat(0);
            }

            nn::Tensor yHat = model.forward(X);

            nn::Tensor loss = criterion(yHat, Y);
            epochLoss += loss.flat(0);

            loss.backward();
            optimizer.step(params);
            optimizer.zeroGrad(params);
            batchesProcessed++;
        }

        if (g_stopTraining) {
            std::cout << "  (Training interrupted by user at epoch " << epoch << ")" << std::endl;
            break;
        }

        if (batchesProcessed > 0) {
            epochLoss /= batchesProcessed;
        }

        // Print every epoch to diagnose training behavior
        std::cout << "  Epoch " << std::setw(3) << epoch << " | MSE Loss: " << std::setw(10) << epochLoss << std::endl;

        if (epoch > 5 && std::abs(prevLoss - epochLoss) < 0.0001f) {
            std::cout << "  (Early stopping — loss plateau at epoch " << epoch << ")" << std::endl;
            break;
        }
        prevLoss = epochLoss;
    }

    std::cout << std::endl;

    // ── Step 4: Test predictions ──
    model.eval();
    std::cout << "=== Prediction Test (Evaluation Mode) ===" << std::endl;
    std::cout << std::setprecision(2);
    std::cout << std::setw(15) << "True y" << std::setw(15) << "Predicted" << std::setw(12) << "Error" << std::endl;
    std::cout << std::string(45, '-') << std::endl;

    std::vector<std::vector<float>> testValues = {
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {10.0f, -10.0f, 50.0f, 20.0f, -30.0f, 5.0f, -2.0f, 15.0f, -15.0f, 10.0f},
        {-50.0f, 80.0f, 90.0f, -40.0f, 60.0f, 75.0f, 0.5f, -80.0f, 20.0f, -45.0f},
        {90.0f, -85.0f, 10.0f, 95.0f, 90.0f, -100.0f, -0.9f, 40.0f, -30.0f, 90.0f},
        {-99.0f, 99.0f, -99.0f, 99.0f, -99.0f, 99.0f, 1.0f, 99.0f, -99.0f, 99.0f},
        {33.0f, -44.0f, 22.0f, 11.0f, -55.0f, 8.0f, -0.1f, 66.0f, -77.0f, 12.0f},
        {-75.0f, -15.0f, 5.0f, 85.0f, 25.0f, 12.0f, 0.7f, -10.0f, 5.0f, -30.0f},
        {5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 0.0f, 5.0f, 5.0f, 5.0f},
        {-20.0f, 30.0f, 40.0f, -50.0f, 10.0f, 2.0f, -0.5f, 10.0f, -20.0f, 40.0f},
        {80.0f, 40.0f, 15.0f, -90.0f, -90.0f, 95.0f, 0.2f, -30.0f, 80.0f, -15.0f},
        {-5.0f, -5.0f, 1.0f, 2.0f, -2.0f, 0.0f, -0.8f, 100.0f, -100.0f, 50.0f},
        {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 0.1f, 7.0f, 8.0f, 9.0f}
    };

    std::vector<float> trueYVals;
    std::vector<float> predYVals;
    float sumTrueY = 0.0f;
    float testMSE = 0.0f;

    for (const auto& x : testValues) {
        float trueY = std::sin(x[0]) + std::cos(x[1]) + std::sqrt(std::abs(x[2])) + (x[3] * x[4]) / 100.0f +
                      std::log(1.0f + std::abs(x[5])) + std::tanh(x[6]) + 0.1f * x[7] - 0.2f * x[8] +
                      0.01f * x[9] * x[9];

        nn::Tensor xTensor(x, {1, 10});
        nn::Tensor pred = model.forward(xTensor);
        float predY = pred.flat(0);
        float error = predY - trueY;
        testMSE += error * error;

        trueYVals.push_back(trueY);
        predYVals.push_back(predY);
        sumTrueY += trueY;

        std::cout << std::setw(15) << trueY << std::setw(15) << predY << std::setw(12) << error << std::endl;
    }
    testMSE /= static_cast<float>(testValues.size());
    std::cout << std::string(45, '-') << std::endl;
    std::cout << std::setprecision(4);
    std::cout << "Test MSE: " << testMSE << std::endl;

    // R^2 and R calculation
    float meanTrueY = sumTrueY / static_cast<float>(testValues.size());
    float tss = 0.0f;
    float rss = 0.0f;
    for (size_t i = 0; i < testValues.size(); ++i) {
        float diff = trueYVals[i] - meanTrueY;
        tss += diff * diff;
        float err = predYVals[i] - trueYVals[i];
        rss += err * err;
    }
    float r2 = 1.0f - (rss / (tss + 1e-8f));
    float r_val = (r2 >= 0.0f) ? std::sqrt(r2) : 0.0f;
    std::cout << "Test R^2: " << r2 << std::endl;
    std::cout << "Test R (Correlation): " << r_val << std::endl;
    std::cout << std::endl;
}

static void runBenchmark() {
    std::cout << "\n=== Part 4: CPU Benchmark (Expression Templates & ThreadPool) ===" << std::endl;
    int size = 10000000;
    std::cout << "Vector size: " << size << std::endl;

    nn::Tensor A({size});
    nn::Tensor B({size});
    nn::Tensor C({size});
    A.fill(1.0f);
    B.fill(2.0f);
    C.fill(3.0f);

    // Expression Templates Benchmark
    auto start = std::chrono::high_resolution_clock::now();
    nn::Tensor D = A + B + C;  // Evaluated lazily in parallel!
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> exprTime = end - start;
    std::cout << "Expression Templates Time (A + B + C): " << exprTime.count() << " ms" << std::endl;

    // Matmul Benchmark
    int matSize = 512;
    std::cout << "\nMatrix size: " << matSize << " x " << matSize << std::endl;
    nn::Tensor M1({matSize, matSize});
    nn::Tensor M2({matSize, matSize});
    M1.fill(1.0f);
    M2.fill(2.0f);

    start = std::chrono::high_resolution_clock::now();
    nn::Tensor M3 = nn::matmul(M1, M2);
    end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> matmulTime = end - start;
    std::cout << "Parallel Matmul Time: " << matmulTime.count() << " ms" << std::endl;
    std::cout << std::endl;
}

static uint32_t swapEndian(uint32_t val) {
    return ((val << 24) & 0xff000000) | ((val << 8) & 0x00ff0000) | ((val >> 8) & 0x0000ff00) |
           ((val >> 24) & 0x000000ff);
}

static std::vector<nn::DataSample> loadMNIST(const std::string& imagePath, const std::string& labelPath) {
    std::ifstream imgFile(imagePath, std::ios::binary);
    std::ifstream lblFile(labelPath, std::ios::binary);

    if (!imgFile.is_open() || !lblFile.is_open()) {
        std::cerr << "Failed to open MNIST files! Run download_mnist.py" << std::endl;
        return {};
    }

    uint32_t magicImg = 0, numImages = 0, numRows = 0, numCols = 0;
    imgFile.read(reinterpret_cast<char*>(&magicImg), 4);
    imgFile.read(reinterpret_cast<char*>(&numImages), 4);
    imgFile.read(reinterpret_cast<char*>(&numRows), 4);
    imgFile.read(reinterpret_cast<char*>(&numCols), 4);
    numImages = swapEndian(numImages);
    numRows = swapEndian(numRows);
    numCols = swapEndian(numCols);

    uint32_t magicLbl = 0, numLabels = 0;
    lblFile.read(reinterpret_cast<char*>(&magicLbl), 4);
    lblFile.read(reinterpret_cast<char*>(&numLabels), 4);
    numLabels = swapEndian(numLabels);

    if (numImages != numLabels) {
        std::cerr << "Image and label counts do not match!" << std::endl;
        return {};
    }

    std::vector<nn::DataSample> dataset;
    dataset.reserve(numImages);

    int imageSize = numRows * numCols;
    std::vector<uint8_t> imgBuf(imageSize);
    uint8_t lbl;

    for (uint32_t i = 0; i < numImages; ++i) {
        imgFile.read(reinterpret_cast<char*>(imgBuf.data()), imageSize);
        lblFile.read(reinterpret_cast<char*>(&lbl), 1);

        nn::Tensor features({1, imageSize});
        for (int j = 0; j < imageSize; ++j) {
            features({0, j}) = imgBuf[j] / 255.0f;
        }

        nn::Tensor label({1, 10});
        label.fill(0.0f);
        if (lbl < 10) label({0, lbl}) = 1.0f;

        dataset.emplace_back(features, label);
    }

    return dataset;
}

static void runMnistDemo() {
    nn::Device::setActive(nn::Device::cpu());
    std::cout << "\n=== Part 5: MNIST Handwritten Digit Recognition ===" << std::endl;
    std::cout << "Loading MNIST dataset..." << std::endl;

    auto trainSamples = loadMNIST("data/mnist/train-images-idx3-ubyte", "data/mnist/train-labels-idx1-ubyte");
    auto testSamples = loadMNIST("data/mnist/t10k-images-idx3-ubyte", "data/mnist/t10k-labels-idx1-ubyte");

    if (trainSamples.empty() || testSamples.empty()) return;

    nn::DataLoader trainLoader(trainSamples, 64);
    nn::DataLoader testLoader(testSamples, 64);
    std::cout << "Train set: " << trainSamples.size() << " samples" << std::endl;
    std::cout << "Test set: " << testSamples.size() << " samples" << std::endl;

    nn::Sequential model;
    model.add(std::make_unique<nn::Linear>(784, 128));
    model.add(nn::Activation::ReLU());
    model.add(std::make_unique<nn::Linear>(128, 10));
    model.add(nn::Activation::Softmax());

    auto params = model.parameters();
    nn::SGD optimizer(0.05f);  // lr=0.05
    nn::CrossEntropyLoss criterion;

    int maxEpochs = 100;
    g_stopTraining = false;
    std::signal(SIGINT, handleSigInt);

    for (int epoch = 1; epoch <= maxEpochs; ++epoch) {
        if (g_stopTraining) break;

        trainLoader.shuffle();
        float epochLoss = 0.0f;
        int correct = 0;
        int total = 0;

        auto start = std::chrono::high_resolution_clock::now();

        for (int batch = 0; batch < trainLoader.numBatches(); ++batch) {
            if (g_stopTraining) break;
            auto batchSamples = trainLoader.getBatch(batch);
            int batchSize = static_cast<int>(batchSamples.size());

            nn::Tensor X({batchSize, 784});
            nn::Tensor Y({batchSize, 10});
            for (int s = 0; s < batchSize; ++s) {
                for (int j = 0; j < 784; ++j) {
                    X({s, j}) = batchSamples[s].features.flat(j);
                }
                for (int j = 0; j < 10; ++j) {
                    Y({s, j}) = batchSamples[s].label.flat(j);
                }
            }

            nn::Tensor yHat = model.forward(X);

            nn::Tensor loss = criterion(yHat, Y);
            epochLoss += loss.flat(0);

            for (int s = 0; s < batchSize; ++s) {
                int predClass = 0;
                int trueClass = 0;
                float maxProb = -1.0f;

                for (int j = 0; j < 10; ++j) {
                    float y_pred = yHat({s, j});
                    float y_true = Y({s, j});

                    if (y_pred > maxProb) {
                        maxProb = y_pred;
                        predClass = j;
                    }
                    if (y_true > 0.5f) {
                        trueClass = j;
                    }
                }

                if (predClass == trueClass) correct++;
                total++;
            }

            loss.backward();
            optimizer.step(params);
            optimizer.zeroGrad(params);
        }

        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> epochTime = end - start;

        if (total > 0) {
            epochLoss /= trainLoader.numBatches();
            float accuracy = 100.0f * correct / total;
            std::cout << "  Epoch " << epoch << " | Time: " << epochTime.count() << "s | Train Loss: " << epochLoss
                      << " | Train Acc: " << accuracy << "%" << std::endl;
        }
    }

    // Evaluate on test set
    int correct = 0;
    int total = 0;
    for (int batch = 0; batch < testLoader.numBatches(); ++batch) {
        auto batchSamples = testLoader.getBatch(batch);
        int batchSize = static_cast<int>(batchSamples.size());
        nn::Tensor X({batchSize, 784});
        nn::Tensor Y({batchSize, 10});
        for (int s = 0; s < batchSize; ++s) {
            for (int j = 0; j < 784; ++j) {
                X({s, j}) = batchSamples[s].features.flat(j);
            }
            for (int j = 0; j < 10; ++j) {
                Y({s, j}) = batchSamples[s].label.flat(j);
            }
        }
        nn::Tensor yHat = model.forward(X);
        for (int s = 0; s < batchSize; ++s) {
            int predClass = 0;
            int trueClass = 0;
            float maxProb = -1.0f;
            for (int j = 0; j < 10; ++j) {
                if (yHat({s, j}) > maxProb) {
                    maxProb = yHat({s, j});
                    predClass = j;
                }
                if (Y({s, j}) > 0.5f) {
                    trueClass = j;
                }
            }
            if (predClass == trueClass) correct++;
            total++;
        }
    }
    std::cout << "  Test Accuracy: " << (100.0f * correct / total) << "%" << std::endl;

    std::cout << "\n=== Interactive MNIST Tester ===" << std::endl;
    std::cout << "Press Enter to view and predict a random test image, or type 'q' to quit." << std::endl;
    std::string input;
    std::mt19937 rng(std::random_device{}());
    std::uniform_int_distribution<int> dist(0, testSamples.size() - 1);

    while (true) {
        std::getline(std::cin, input);
        if (input == "q" || input == "Q") break;

        int idx = dist(rng);
        const auto& sample = testSamples[idx];

        std::cout << "\nImage " << idx << ":" << std::endl;
        for (int r = 0; r < 28; ++r) {
            for (int c = 0; c < 28; ++c) {
                float val = sample.features.flat(r * 28 + c);
                if (val > 0.7f)
                    std::cout << "@@";
                else if (val > 0.4f)
                    std::cout << "##";
                else if (val > 0.1f)
                    std::cout << "..";
                else
                    std::cout << "  ";
            }
            std::cout << std::endl;
        }

        nn::Tensor X({1, 784});
        for (int j = 0; j < 784; ++j) {
            X({0, j}) = sample.features.flat(j);
        }

        nn::Tensor yHat = model.forward(X);

        int trueClass = 0;
        for (int j = 0; j < 10; ++j) {
            if (sample.label.flat(j) > 0.5f) trueClass = j;
        }

        int predClass = 0;
        float maxProb = -1.0f;
        std::cout << "\nClass Probabilities:" << std::endl;
        for (int j = 0; j < 10; ++j) {
            float prob = yHat({0, j});
            std::cout << "  [" << j << "]: " << (prob * 100.0f) << "%" << std::endl;
            if (prob > maxProb) {
                maxProb = prob;
                predClass = j;
            }
        }

        std::cout << "---------------------------------" << std::endl;
        std::cout << "True Label: " << trueClass << std::endl;
        if (predClass == trueClass) {
            std::cout << "Prediction: " << predClass << " (CORRECT \u2714) - Confidence: " << (maxProb * 100.0f) << "%"
                      << std::endl;
        } else {
            std::cout << "Prediction: " << predClass << " (WRONG \u2718) - Confidence: " << (maxProb * 100.0f) << "%"
                      << std::endl;
        }
        std::cout << "---------------------------------" << std::endl;
        std::cout << "\nPress Enter for next, 'q' to quit...";
    }
}

int main() {
    std::cout << "================================================================" << std::endl;
    std::cout << "   CS200 C++ Deep Learning Library — GPU Acceleration Demo" << std::endl;
    std::cout << "   Ported from C# Perceptron project" << std::endl;
    std::cout << "================================================================" << std::endl;
    std::cout << std::endl;

    if (!runSmokeTests()) {
        std::cerr << "Smoke tests failed! Aborting training demo." << std::endl;
        return 1;
    }
    std::cout << std::endl;

    runTrainingDemo();

    runBenchmark();

    runComplexRegressionDemo();

    runResNetRegressionDemo();

    std::cout << "================================================================" << std::endl;
    std::cout << "   Phase 1 Complete — All systems operational" << std::endl;
    std::cout << "================================================================" << std::endl;
    return 0;
}
