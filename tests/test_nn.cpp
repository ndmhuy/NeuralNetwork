#include <iostream>
#include <cmath>
#include <vector>
#include <memory>
#include <random>
#include "nn/Core/AlignedAllocator.hpp"
#include "nn/Tensor/Tensor.hpp"
#include "nn/Tensor/Matrix.hpp"
#include "nn/Tensor/Vector.hpp"
#include "nn/Module/Linear.hpp"
#include "nn/Module/Activation.hpp"
#include "nn/Module/Sequential.hpp"
#include "nn/Module/Dropout.hpp"
#include "nn/Module/BatchNorm.hpp"
#include "nn/Module/ResidualBlock.hpp"
#include "nn/Optim/SGD.hpp"
#include "nn/Autograd/NoGrad.hpp"
#include "nn/Loss/MSELoss.hpp"
#include "nn/Loss/CrossEntropyLoss.hpp"
#include "nn/Optim/Adam.hpp"
#include "nn/Module/SequentialBuilder.hpp"
#include "nn/Training/Callback.hpp"
#include "nn/Training/Checkpoint.hpp"
#include "nn/Data/DataLoader.hpp"

// ── Custom Assertion Harness ──
#define ASSERT_TRUE(cond) \
    do { \
        if (!(cond)) { \
            std::cerr << "Assertion failed: " << #cond << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return false; \
        } \
    } while (0)

#define ASSERT_FALSE(cond) ASSERT_TRUE(!(cond))

#define ASSERT_EQ(val1, val2) \
    do { \
        if ((val1) != (val2)) { \
            std::cerr << "Assertion failed: " << #val1 << " == " << #val2 \
                      << " (Actual: " << (val1) << " vs " << (val2) << ") at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return false; \
        } \
    } while (0)

#define ASSERT_FLOAT_EQ(val1, val2, eps) \
    do { \
        if (std::abs((val1) - (val2)) > (eps)) { \
            std::cerr << "Assertion failed: |" << #val1 << " - " << #val2 << "| < " << #eps \
                      << " (Actual: " << (val1) << " vs " << (val2) << ", Diff: " << std::abs((val1) - (val2)) \
                      << ") at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return false; \
        } \
    } while (0)

#define RUN_TEST(test_func) \
    do { \
        std::cout << "[ RUN      ] " << #test_func << std::endl; \
        if (test_func()) { \
            std::cout << "[       OK ] " << #test_func << std::endl; \
        } else { \
            std::cout << "[  FAILED  ] " << #test_func << std::endl; \
            return 1; \
        } \
    } while (0)

// ── Test 1: Aligned Allocator ──
bool test_aligned_allocator() {
    nn::AlignedAllocator<float, 128> allocator;
    constexpr size_t numElements = 1000;
    float* ptr = allocator.allocate(numElements);
    ASSERT_TRUE(ptr != nullptr);
    
    // Check 128-byte alignment (address modulo 128 should be 0)
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    ASSERT_EQ(addr % 128, 0u);

    // Populate and verify we can read/write
    for (size_t i = 0; i < numElements; ++i) {
        ptr[i] = static_cast<float>(i) * 1.5f;
    }
    ASSERT_FLOAT_EQ(ptr[10], 15.0f, 1e-5f);

    allocator.deallocate(ptr, numElements);
    return true;
}

// ── Test 2: Tensor Basics ──
bool test_tensor_basics() {
    nn::Tensor t({2, 3, 4});
    ASSERT_EQ(t.rank(), 3);
    ASSERT_EQ(t.size(), 24);
    ASSERT_EQ(t.shape()[0], 2);
    ASSERT_EQ(t.shape()[1], 3);
    ASSERT_EQ(t.shape()[2], 4);

    // Fill with values
    float val = 0.0f;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 4; ++k) {
                t({i, j, k}) = val;
                val += 1.0f;
            }
        }
    }

    // Verify indices
    ASSERT_FLOAT_EQ(t({0, 0, 0}), 0.0f, 1e-5f);
    ASSERT_FLOAT_EQ(t({0, 1, 2}), 6.0f, 1e-5f);
    ASSERT_FLOAT_EQ(t({1, 2, 3}), 23.0f, 1e-5f);

    // Test cloning (independent storage)
    nn::Tensor cloned = t.clone();
    ASSERT_FLOAT_EQ(cloned({1, 2, 3}), 23.0f, 1e-5f);
    cloned({1, 2, 3}) = 99.0f;
    ASSERT_FLOAT_EQ(t({1, 2, 3}), 23.0f, 1e-5f); // Original should remain unchanged

    // Test reshaping
    nn::Tensor reshaped = t.view({4, 6});
    ASSERT_EQ(reshaped.rank(), 2);
    ASSERT_EQ(reshaped.shape()[0], 4);
    ASSERT_EQ(reshaped.shape()[1], 6);
    ASSERT_FLOAT_EQ(reshaped({0, 0}), 0.0f, 1e-5f);
    ASSERT_FLOAT_EQ(reshaped({1, 2}), 8.0f, 1e-5f);
    ASSERT_FLOAT_EQ(reshaped({3, 5}), 23.0f, 1e-5f);

    return true;
}

// ── Test 3: Matrix Transpose and Views ──
bool test_matrix_operations() {
    nn::Matrix M(2, 3);
    M({0, 0}) = 1.0f; M({0, 1}) = 2.0f; M({0, 2}) = 3.0f;
    M({1, 0}) = 4.0f; M({1, 1}) = 5.0f; M({1, 2}) = 6.0f;

    ASSERT_EQ(M.rows(), 2);
    ASSERT_EQ(M.cols(), 3);

    // Transpose
    nn::Matrix Mt = M.transpose();
    ASSERT_EQ(Mt.rows(), 3);
    ASSERT_EQ(Mt.cols(), 2);
    ASSERT_FLOAT_EQ(Mt({0, 0}), 1.0f, 1e-5f);
    ASSERT_FLOAT_EQ(Mt({0, 1}), 4.0f, 1e-5f);
    ASSERT_FLOAT_EQ(Mt({1, 0}), 2.0f, 1e-5f);
    ASSERT_FLOAT_EQ(Mt({2, 1}), 6.0f, 1e-5f);

    // Double transpose should yield original matrix shape/contents
    nn::Matrix Mtt = Mt.transpose();
    ASSERT_EQ(Mtt.rows(), 2);
    ASSERT_EQ(Mtt.cols(), 3);
    ASSERT_FLOAT_EQ(Mtt({1, 2}), 6.0f, 1e-5f);

    return true;
}

// ── Test 4: Vector Operations ──
bool test_vector_operations() {
    nn::Vector v1({1.0f, 2.0f, 3.0f});
    nn::Vector v2({4.0f, 5.0f, 6.0f});

    ASSERT_EQ(v1.dimension(), 3);
    ASSERT_EQ(v2.dimension(), 3);

    // Dot product: 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
    float dotResult = nn::Vector::dot(v1, v2);
    ASSERT_FLOAT_EQ(dotResult, 32.0f, 1e-5f);

    return true;
}

// ── Test 5: Model Regression - Linear Function (y = 2x + 1) ──
bool test_model_regression_linear() {
    // Generate simple linear data
    std::mt19937 gen(1337);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // Create a model: single Linear(1, 1) layer
    nn::Sequential model;
    model.add(std::make_unique<nn::Linear>(1, 1));
    auto params = model.parameters();

    // Optimizer
    nn::SGD optimizer(0.05f); // Learning rate

    // Train for 200 epochs (each epoch uses 50 points in mini-batches)
    const int epochs = 100;
    const int numSamples = 100;

    float finalLoss = 0.0f;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        finalLoss = 0.0f;
        for (int i = 0; i < numSamples; ++i) {
            float xVal = dist(gen);
            float yTrue = 2.0f * xVal + 1.0f;

            nn::Tensor X({xVal}, {1, 1});
            nn::Tensor Y({yTrue}, {1, 1});

            // Forward
            nn::Tensor yPred = model.forward(X);

            // MSE loss element
            float diff = yPred.flat(0) - Y.flat(0);
            finalLoss += diff * diff;

            // Gradient: dL/dPred = yPred - Y
            nn::Tensor grad({diff}, {1, 1});

            // Backward
            yPred.backward(grad);

            // Step & zero
            optimizer.step(params);
            optimizer.zeroGrad(params);
        }
        finalLoss /= numSamples;
    }

    std::cout << "      Linear regression (y = 2x + 1) final loss: " << finalLoss << std::endl;
    ASSERT_TRUE(finalLoss < 0.05f);

    // Evaluate predictions at x = 3 (expected: 2*3 + 1 = 7)
    nn::Tensor testInput({3.0f}, {1, 1});
    nn::Tensor testPred = model.forward(testInput);
    std::cout << "      Prediction for x=3: " << testPred.flat(0) << " (expected: 7.0)" << std::endl;
    ASSERT_FLOAT_EQ(testPred.flat(0), 7.0f, 0.5f);

    return true;
}

// ── Test 6: Model Regression - Quadratic Function (y = x^2) ──
bool test_model_regression_quadratic() {
    // Generate quadratic data
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    // Create a model: Linear(1, 16) -> Tanh -> Linear(16, 1)
    nn::Sequential model;
    model.add(std::make_unique<nn::Linear>(1, 16));
    model.add(nn::Activation::Tanh());
    model.add(std::make_unique<nn::Linear>(16, 1));
    auto params = model.parameters();

    nn::SGD optimizer(0.01f);

    // Train for a few epochs and verify that loss decreases
    const int epochs = 50;
    const int numSamples = 200;
    float firstLoss = 0.0f;
    float lastLoss = 0.0f;

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float epochLoss = 0.0f;
        for (int i = 0; i < numSamples; ++i) {
            float xVal = dist(gen);
            float yTrue = xVal * xVal;

            nn::Tensor X({xVal}, {1, 1});
            nn::Tensor Y({yTrue}, {1, 1});

            nn::Tensor yPred = model.forward(X);

            float diff = yPred.flat(0) - Y.flat(0);
            epochLoss += diff * diff;

            nn::Tensor grad({diff}, {1, 1});
            yPred.backward(grad);

            optimizer.step(params);
            optimizer.zeroGrad(params);
        }
        epochLoss /= numSamples;

        if (epoch == 0) firstLoss = epochLoss;
        lastLoss = epochLoss;
    }

    std::cout << "      Quadratic regression (y = x^2) First Loss: " << firstLoss
              << " -> Final Loss: " << lastLoss << std::endl;
    
    // Verify that the loss actually decreased substantially
    ASSERT_TRUE(lastLoss < firstLoss);
    ASSERT_TRUE(lastLoss < 8.0f); // Should fit reasonably well

    return true;
}

// ── Test 7: Fused Autograd via Expression Templates ──
bool test_fused_autograd() {
    nn::Tensor A({2.0f}, {1});
    nn::Tensor B({3.0f}, {1});
    nn::Tensor C({4.0f}, {1});

    A.setRequiresGrad(true);
    B.setRequiresGrad(true);
    C.setRequiresGrad(true);

    // T = A * B + C
    nn::Tensor T = A.lazy() * B.lazy() + C.lazy();

    ASSERT_FLOAT_EQ(T.flat(0), 10.0f, 1e-5f);
    ASSERT_TRUE(T.requiresGrad());
    ASSERT_TRUE(T.gradFn() != nullptr);

    T.backward(nn::Tensor({1.0f}, {1}));

    ASSERT_TRUE(A.grad() != nullptr);
    ASSERT_TRUE(B.grad() != nullptr);
    ASSERT_TRUE(C.grad() != nullptr);

    ASSERT_FLOAT_EQ(A.grad()->flat(0), 3.0f, 1e-5f);
    ASSERT_FLOAT_EQ(B.grad()->flat(0), 2.0f, 1e-5f);
    ASSERT_FLOAT_EQ(C.grad()->flat(0), 1.0f, 1e-5f);

    // Reset grads and test A + B + C
    A.setGrad(nullptr);
    B.setGrad(nullptr);
    C.setGrad(nullptr);

    nn::Tensor T2 = A.lazy() + B.lazy() + C.lazy();
    ASSERT_FLOAT_EQ(T2.flat(0), 9.0f, 1e-5f);

    T2.backward(nn::Tensor({1.0f}, {1}));

    ASSERT_FLOAT_EQ(A.grad()->flat(0), 1.0f, 1e-5f);
    ASSERT_FLOAT_EQ(B.grad()->flat(0), 1.0f, 1e-5f);
    ASSERT_FLOAT_EQ(C.grad()->flat(0), 1.0f, 1e-5f);

    return true;
}

// ── Test 8: Transcendental Math Expressions and Autograd ──
bool test_transcendental_autograd() {
    nn::Tensor A({0.0f}, {1});
    nn::Tensor B({0.0f}, {1});

    A.setRequiresGrad(true);
    B.setRequiresGrad(true);

    // T = sin(A) + cos(B)
    nn::Tensor T = nn::sin(A) + nn::cos(B);
    ASSERT_FLOAT_EQ(T.flat(0), 1.0f, 1e-5f);

    T.backward(nn::Tensor({1.0f}, {1}));
    ASSERT_FLOAT_EQ(A.grad()->flat(0), 1.0f, 1e-5f);   // d(sin A)/dA = cos(0) = 1
    ASSERT_FLOAT_EQ(B.grad()->flat(0), 0.0f, 1e-5f);   // d(cos B)/dB = -sin(0) = 0

    // Reset grads and test log(exp(A))
    A.setGrad(nullptr);
    nn::Tensor T2 = nn::log(nn::exp(A)); // A is 0, exp(0)=1, log(1)=0
    ASSERT_FLOAT_EQ(T2.flat(0), 0.0f, 1e-5f);

    T2.backward(nn::Tensor({1.0f}, {1}));
    ASSERT_FLOAT_EQ(A.grad()->flat(0), 1.0f, 1e-5f);   // d(log(exp(x)))/dx = 1

    // Test Sqrt
    nn::Tensor C({4.0f}, {1});
    C.setRequiresGrad(true);
    nn::Tensor T3 = nn::sqrt(C);
    ASSERT_FLOAT_EQ(T3.flat(0), 2.0f, 1e-5f);

    T3.backward(nn::Tensor({1.0f}, {1}));
    ASSERT_FLOAT_EQ(C.grad()->flat(0), 0.25f, 1e-5f);  // d(sqrt x)/dx = 1/(2*sqrt(4)) = 0.25

    return true;
}

// ── Test 9: NoGrad RAII Guard ──
bool test_nograd() {
    nn::Tensor A({2.0f}, {1});
    nn::Tensor B({3.0f}, {1});
    A.setRequiresGrad(true);
    B.setRequiresGrad(true);

    nn::Tensor C({1});
    {
        nn::NoGrad guard;
        C = A.lazy() * B.lazy();
    }
    ASSERT_FLOAT_EQ(C.flat(0), 6.0f, 1e-5f);
    ASSERT_FALSE(C.requiresGrad());
    ASSERT_TRUE(C.gradFn() == nullptr);

    // After exiting NoGrad, gradient tracking should be restored
    nn::Tensor D = A.lazy() * B.lazy();
    ASSERT_TRUE(D.requiresGrad());
    ASSERT_TRUE(D.gradFn() != nullptr);

    return true;
}

// ── Test 10: Autograd-Aware Loss Functions ──
bool test_losses() {
    // 1. MSELoss test
    nn::Tensor yPred({1.0f, 2.0f, 3.0f}, {3, 1});
    nn::Tensor yTrue({1.5f, 2.5f, 2.0f}, {3, 1});
    yPred.setRequiresGrad(true);

    nn::MSELoss mse;
    nn::Tensor loss = mse(yPred, yTrue);
    // Loss calculation: ((1.0-1.5)^2 + (2.0-2.5)^2 + (3.0-2.0)^2) / (2 * 3)
    //                 = (0.25 + 0.25 + 1.0) / 6 = 1.5 / 6 = 0.25
    ASSERT_FLOAT_EQ(loss.flat(0), 0.25f, 1e-5f);

    loss.backward();
    ASSERT_TRUE(yPred.grad() != nullptr);
    // Gradient: dL/dyPred = (yPred - yTrue) / 3
    // [0.5 / 3, 0.5 / 3, -1.0 / 3] = [-0.16666, -0.16666, 0.33333]
    ASSERT_FLOAT_EQ(yPred.grad()->flat(0), -0.5f / 3.0f, 1e-5f);
    ASSERT_FLOAT_EQ(yPred.grad()->flat(1), -0.5f / 3.0f, 1e-5f);
    ASSERT_FLOAT_EQ(yPred.grad()->flat(2), 1.0f / 3.0f, 1e-5f);

    // 2. CrossEntropyLoss test
    nn::Tensor yPredCE({0.1f, 0.8f, 0.1f, 0.2f, 0.2f, 0.6f}, {2, 3}); // batchSize=2, classes=3 (Softmax output)
    nn::Tensor yTrueCE({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}, {2, 3}); // one-hot labels
    yPredCE.setRequiresGrad(true);

    nn::CrossEntropyLoss ce;
    nn::Tensor lossCE = ce(yPredCE, yTrueCE);
    // CE loss calculation: - (log(0.8) + log(0.6)) / 2
    //                    = - (-0.22314 + -0.51082) / 2 = 0.73396 / 2 = 0.36698
    ASSERT_FLOAT_EQ(lossCE.flat(0), 0.36698f, 1e-4f);

    lossCE.backward();
    ASSERT_TRUE(yPredCE.grad() != nullptr);
    // Gradient: dL/dInput = - target / (input * batchSize)
    // For batch 0 (target index 1): [0, -1.0 / (0.8 * 2), 0] = [0, -0.625, 0]
    // For batch 1 (target index 2): [0, 0, -1.0 / (0.6 * 2)] = [0, 0, -0.83333]
    ASSERT_FLOAT_EQ((*yPredCE.grad())({0, 1}), -0.625f, 1e-5f);
    ASSERT_FLOAT_EQ((*yPredCE.grad())({1, 2}), -0.83333f, 1e-5f);

    return true;
}

// ── Test 11: Dropout Layer ──
bool test_dropout() {
    nn::Tensor input({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3});
    input.setRequiresGrad(true);

    // Test Eval Mode: output should be identical to input
    nn::Dropout dropout(0.5f);
    dropout.eval();
    nn::Tensor outEval = dropout.forward(input);
    for (int i = 0; i < 6; ++i) {
        ASSERT_FLOAT_EQ(outEval.flat(i), input.flat(i), 1e-5f);
    }
    
    // Eval backward should just pass through gradient
    outEval.backward(input); // backprop input as gradient
    ASSERT_TRUE(input.grad() != nullptr);
    for (int i = 0; i < 6; ++i) {
        ASSERT_FLOAT_EQ(input.grad()->flat(i), input.flat(i), 1e-5f);
    }

    // Reset input grad
    input.setGrad(nullptr);

    // Test Train Mode: some activations should be dropped, others scaled by 1/(1-p) = 2.0
    dropout.train();
    nn::Tensor outTrain = dropout.forward(input);

    // We expect: outTrain[i] is either 0.0f or input[i] * 2.0f
    for (int i = 0; i < 6; ++i) {
        float val = outTrain.flat(i);
        if (val != 0.0f) {
            ASSERT_FLOAT_EQ(val, input.flat(i) * 2.0f, 1e-5f);
        }
    }

    // Train backward: dL/dX = dL/dY * mask
    nn::Tensor gradOutput({1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, {2, 3});
    outTrain.backward(gradOutput);

    ASSERT_TRUE(input.grad() != nullptr);
    for (int i = 0; i < 6; ++i) {
        float val = outTrain.flat(i);
        float gradVal = input.grad()->flat(i);
        if (val == 0.0f) {
            ASSERT_FLOAT_EQ(gradVal, 0.0f, 1e-5f);
        } else {
            ASSERT_FLOAT_EQ(gradVal, 2.0f, 1e-5f);
        }
    }

    return true;
}

// ── Test 12: BatchNorm Layer ──
bool test_batchnorm() {
    // 3 samples, 2 features
    nn::Tensor input({
        1.0f, 2.0f,
        3.0f, 1.0f,
        5.0f, 6.0f
    }, {3, 2});
    input.setRequiresGrad(true);

    nn::BatchNorm bn(2, 1e-5f, 0.1f);

    // Test Forward (Training Mode)
    nn::Tensor outTrain = bn.forward(input);

    float mean0 = 3.0f;
    float var0 = 8.0f / 3.0f;
    float mean1 = 3.0f;
    float var1 = 14.0f / 3.0f;

    // Check shapes
    ASSERT_EQ(outTrain.shape()[0], 3);
    ASSERT_EQ(outTrain.shape()[1], 2);

    // Check normalized values
    ASSERT_FLOAT_EQ(outTrain({0, 0}), (1.0f - mean0) / std::sqrt(var0 + 1e-5f), 1e-4f);
    ASSERT_FLOAT_EQ(outTrain({0, 1}), (2.0f - mean1) / std::sqrt(var1 + 1e-5f), 1e-4f);

    // Check that running stats are updated
    ASSERT_FLOAT_EQ(bn.runningMean().flat(0), 0.3f, 1e-5f);
    ASSERT_FLOAT_EQ(bn.runningMean().flat(1), 0.3f, 1e-5f);
    ASSERT_FLOAT_EQ(bn.runningVar().flat(0), 0.9f * 1.0f + 0.1f * var0, 1e-5f);
    ASSERT_FLOAT_EQ(bn.runningVar().flat(1), 0.9f * 1.0f + 0.1f * var1, 1e-5f);

    // Test Backward (Training Mode) - Numerical Gradient Check
    nn::Tensor gradOutput({
        1.5f, -0.5f,
        2.0f, 1.0f,
        -1.0f, 0.5f
    }, {3, 2});

    outTrain.backward(gradOutput);
    ASSERT_TRUE(input.grad() != nullptr);

    // Reset gradients
    input.setGrad(nullptr);
    bn.parameters()[0]->setGrad(nullptr); // gamma
    bn.parameters()[1]->setGrad(nullptr); // beta

    // Re-run forward/backward to get clean analytical gradients
    nn::Tensor outTrain2 = bn.forward(input);
    outTrain2.backward(gradOutput);

    float analyticalGrad = input.grad()->flat(2); // input({1, 0}) is index 2

    // Finite difference check for input({1, 0})
    float eps = 1e-4f;
    float originalVal = input.flat(2);

    input.flat(2) = originalVal + eps;
    nn::Tensor outPlus = bn.forward(input);
    float lossPlus = 0.0f;
    for(int i = 0; i < 6; ++i) lossPlus += outPlus.flat(i) * gradOutput.flat(i);

    input.flat(2) = originalVal - eps;
    nn::Tensor outMinus = bn.forward(input);
    float lossMinus = 0.0f;
    for(int i = 0; i < 6; ++i) lossMinus += outMinus.flat(i) * gradOutput.flat(i);

    input.flat(2) = originalVal; // restore

    float numericalGrad = (lossPlus - lossMinus) / (2.0f * eps);
    float diff = std::abs(analyticalGrad - numericalGrad);
    ASSERT_TRUE(diff < 1e-2f);

    // Test Eval Mode
    bn.eval();
    nn::Tensor outEval = bn.forward(input);
    float evalVar0 = bn.runningVar().flat(0);
    float evalMean0 = bn.runningMean().flat(0);
    ASSERT_FLOAT_EQ(outEval({0, 0}), (1.0f - evalMean0) / std::sqrt(evalVar0 + 1e-5f), 1e-4f);

    return true;
}

// ── Test 13: ResidualBlock (Identity Skip Connection) ──
bool test_residual_block() {
    // Create an input tensor [2, 2]
    nn::Tensor input({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2});
    input.setRequiresGrad(true);

    // Create a 2x2 linear layer to wrap
    auto linear = std::make_unique<nn::Linear>(2, 2);
    
    // Set weights and bias to deterministic values for analytical check
    auto params = linear->parameters();
    nn::Tensor& weights = *params[0];
    nn::Tensor& bias = *params[1];
    
    weights.fill(0.0f);
    weights.rawData()[0] = 1.0f; // weights[0][0] = 1
    weights.rawData()[3] = 1.0f; // weights[1][1] = 1
    bias.fill(0.0f);

    auto block = std::make_unique<nn::ResidualBlock>(std::move(linear));

    // Forward: y = x + Linear(x)
    // Linear(x) = x * W + b. Since W is Identity, Linear(x) = x.
    // Therefore, y = x + x = 2x.
    nn::Tensor output = block->forward(input);

    ASSERT_EQ(output.shape()[0], 2);
    ASSERT_EQ(output.shape()[1], 2);
    ASSERT_FLOAT_EQ(output.flat(0), 2.0f, 1e-5f);
    ASSERT_FLOAT_EQ(output.flat(1), 4.0f, 1e-5f);
    ASSERT_FLOAT_EQ(output.flat(2), 6.0f, 1e-5f);
    ASSERT_FLOAT_EQ(output.flat(3), 8.0f, 1e-5f);

    // Backward: dy = [1, 1, 1, 1]
    nn::Tensor gradOutput({1.0f, 1.0f, 1.0f, 1.0f}, {2, 2});
    output.backward(gradOutput);

    // Verify input gradient: dy/dx = 1 + dLinear(x)/dx = 1 + W^T = 1 + I = 2 * I.
    // So gradInput = 2 * gradOutput = [2, 2, 2, 2].
    ASSERT_TRUE(input.grad() != nullptr);
    ASSERT_FLOAT_EQ(input.grad()->flat(0), 2.0f, 1e-5f);
    ASSERT_FLOAT_EQ(input.grad()->flat(1), 2.0f, 1e-5f);
    ASSERT_FLOAT_EQ(input.grad()->flat(2), 2.0f, 1e-5f);
    ASSERT_FLOAT_EQ(input.grad()->flat(3), 2.0f, 1e-5f);

    // Verify parameter gradients: dL/dW = x^T * gradOutput.
    // x = [1, 2; 3, 4], x^T = [1, 3; 2, 4].
    // x^T * gradOutput = [1*1+3*1, 1*1+3*1; 2*1+4*1, 2*1+4*1] = [4, 4; 6, 6].
    ASSERT_TRUE(weights.grad() != nullptr);
    ASSERT_FLOAT_EQ(weights.grad()->flat(0), 4.0f, 1e-5f);
    ASSERT_FLOAT_EQ(weights.grad()->flat(1), 4.0f, 1e-5f);
    ASSERT_FLOAT_EQ(weights.grad()->flat(2), 6.0f, 1e-5f);
    ASSERT_FLOAT_EQ(weights.grad()->flat(3), 6.0f, 1e-5f);

    // dL/db = sum along batch: [2, 2].
    ASSERT_TRUE(bias.grad() != nullptr);
    ASSERT_FLOAT_EQ(bias.grad()->flat(0), 2.0f, 1e-5f);
    ASSERT_FLOAT_EQ(bias.grad()->flat(1), 2.0f, 1e-5f);

    return true;
}

// ── Test 14: ResidualBlock (With Projection Shortcut & Finite Difference Grad Check) ──
bool test_residual_block_projection() {
    nn::Tensor input({
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f
    }, {2, 3});
    input.setRequiresGrad(true);

    auto linear = std::make_unique<nn::Linear>(3, 2);
    auto shortcut = std::make_unique<nn::Linear>(3, 2);

    auto linear_params = linear->parameters();
    nn::Tensor& lw = *linear_params[0];
    nn::Tensor& lb = *linear_params[1];
    lw.fill(0.1f);
    lb.fill(0.2f);

    auto shortcut_params = shortcut->parameters();
    nn::Tensor& sw = *shortcut_params[0];
    nn::Tensor& sb = *shortcut_params[1];
    sw.fill(0.3f);
    sb.fill(0.4f);

    auto block = std::make_unique<nn::ResidualBlock>(std::move(linear), std::move(shortcut));

    // Forward
    nn::Tensor output = block->forward(input);
    ASSERT_EQ(output.shape()[0], 2);
    ASSERT_EQ(output.shape()[1], 2);

    // Backward
    nn::Tensor gradOutput({1.5f, 2.5f, -0.5f, 0.5f}, {2, 2});
    output.backward(gradOutput);

    // Get analytical gradient of shortcut weight at index 2
    float analyticalGrad = sw.grad()->flat(2);

    // Finite difference check
    float eps = 1e-4f;
    float originalVal = sw.flat(2);

    // f(w + eps)
    sw.flat(2) = originalVal + eps;
    nn::Tensor outPlus = block->forward(input);
    float lossPlus = 0.0f;
    for (int i = 0; i < 4; ++i) lossPlus += outPlus.flat(i) * gradOutput.flat(i);

    // f(w - eps)
    sw.flat(2) = originalVal - eps;
    nn::Tensor outMinus = block->forward(input);
    float lossMinus = 0.0f;
    for (int i = 0; i < 4; ++i) lossMinus += outMinus.flat(i) * gradOutput.flat(i);

    sw.flat(2) = originalVal; // restore

    float numericalGrad = (lossPlus - lossMinus) / (2.0f * eps);
    float diff = std::abs(analyticalGrad - numericalGrad);
    ASSERT_TRUE(diff < 1e-2f);

    return true;
}

// ── Test 15: Adam Optimizer ──
bool test_adam_optimizer() {
    nn::Tensor param({1.0f, 2.0f}, {1, 2});
    param.setRequiresGrad(true);
    
    nn::Tensor grad({0.1f, -0.2f}, {1, 2});
    param.setGrad(std::make_shared<nn::Tensor>(grad));
    
    std::vector<nn::Tensor*> params = {&param};
    nn::Adam optimizer(0.1f, 0.9f, 0.999f, 1e-8f);
    
    optimizer.step(params);
    
    // m1 = 0.9 * 0 + 0.1 * g = 0.1 * g = [0.01, -0.02]
    // v1 = 0.999 * 0 + 0.001 * g^2 = [0.00001, 0.00004]
    // m_hat = m1 / (1 - 0.9^1) = m1 / 0.1 = g = [0.1, -0.2]
    // v_hat = v1 / (1 - 0.999^1) = v1 / 0.001 = g^2 = [0.01, 0.04]
    // step = lr * m_hat / (sqrt(v_hat) + eps) = 0.1 * sign(g) = [0.1, -0.1]
    // new_param = param - step = [1.0 - 0.1, 2.0 - (-0.1)] = [0.9, 2.1]
    ASSERT_FLOAT_EQ(param.flat(0), 0.9f, 1e-4f);
    ASSERT_FLOAT_EQ(param.flat(1), 2.1f, 1e-4f);
    return true;
}

// ── Test 16: SequentialBuilder ──
bool test_sequential_builder() {
    nn::SequentialBuilder builder;
    builder.add<nn::Linear>(10, 20)
           .add<nn::BatchNorm>(20)
           .add(nn::Activation::ReLU());
    auto seq = builder.build();
    ASSERT_TRUE(seq != nullptr);
    ASSERT_EQ(seq->parameters().size(), 4); // 2 from Linear, 2 from BatchNorm
    return true;
}

// ── Test 17: Checkpoint (Memento) ──
bool test_checkpoint_memento() {
    nn::Tensor w1({1.5f, -2.5f, 3.0f}, {1, 3});
    nn::Tensor w2({0.5f, 1.2f, -0.8f}, {1, 3});
    
    std::string path = "test_checkpoint.bin";
    std::vector<nn::Tensor*> params = {&w1, &w2};
    
    ASSERT_TRUE(nn::Checkpoint::save(path, params));
    
    w1.fill(0.0f);
    w2.fill(0.0f);
    
    ASSERT_TRUE(nn::Checkpoint::load(path, params));
    
    ASSERT_FLOAT_EQ(w1.flat(0), 1.5f, 1e-5f);
    ASSERT_FLOAT_EQ(w1.flat(1), -2.5f, 1e-5f);
    ASSERT_FLOAT_EQ(w2.flat(2), -0.8f, 1e-5f);
    
    std::remove(path.c_str());
    return true;
}

// ── Test 18: DataLoader Iterator ──
bool test_dataloader_iterator() {
    std::vector<nn::DataSample> samples;
    for (int i = 0; i < 10; ++i) {
        nn::Tensor features({static_cast<float>(i)}, {1});
        nn::Tensor label({static_cast<float>(i * 2)}, {1});
        samples.push_back({features, label});
    }
    
    nn::DataLoader loader(samples, 3);
    
    int batchCount = 0;
    for (auto batch : loader) {
        ASSERT_EQ(batch.size(), 3);
        batchCount++;
    }
    ASSERT_EQ(batchCount, 3);
    return true;
}

int main() {
    std::cout << "========================================================\n";
    std::cout << "                NN LIBRARY UNIT TESTS                   \n";
    std::cout << "========================================================\n";

    RUN_TEST(test_aligned_allocator);
    RUN_TEST(test_tensor_basics);
    RUN_TEST(test_matrix_operations);
    RUN_TEST(test_vector_operations);
    RUN_TEST(test_model_regression_linear);
    RUN_TEST(test_model_regression_quadratic);
    RUN_TEST(test_fused_autograd);
    RUN_TEST(test_transcendental_autograd);
    RUN_TEST(test_nograd);
    RUN_TEST(test_losses);
    RUN_TEST(test_dropout);
    RUN_TEST(test_batchnorm);
    RUN_TEST(test_residual_block);
    RUN_TEST(test_residual_block_projection);
    RUN_TEST(test_adam_optimizer);
    RUN_TEST(test_sequential_builder);
    RUN_TEST(test_checkpoint_memento);
    RUN_TEST(test_dataloader_iterator);

    std::cout << "========================================================\n";
    std::cout << "              ALL TESTS PASSED SUCCESSFULLY!            \n";
    std::cout << "========================================================\n";
    return 0;
}
