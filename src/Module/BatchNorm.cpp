#include "nn/Module/BatchNorm.hpp"
#include "nn/Autograd/ModuleBackward.hpp"
#include "nn/Autograd/NoGrad.hpp"
#include <cmath>
#include <stdexcept>

namespace nn {

BatchNorm::BatchNorm(int numFeatures, float eps, float momentum)
    : numFeatures_(numFeatures),
      eps_(eps),
      momentum_(momentum),
      gamma_({1, numFeatures}),
      beta_({1, numFeatures}),
      runningMean_({1, numFeatures}),
      runningVar_({1, numFeatures}),
      xHat_({1}),
      stdInv_({1}),
      mean_({1}),
      var_({1}) {
    
    gamma_.setRequiresGrad(true);
    beta_.setRequiresGrad(true);

    gamma_.fill(1.0f);
    beta_.fill(0.0f);

    runningMean_.fill(0.0f);
    runningVar_.fill(1.0f);
}

Tensor BatchNorm::forward(const Tensor& input) {
    if (input.rank() != 2) {
        throw std::invalid_argument("BatchNorm only supports 2D inputs [batchSize, features]");
    }
    int batchSize = input.shape()[0];
    int features = input.shape()[1];
    if (features != numFeatures_) {
        throw std::invalid_argument("Input feature size does not match numFeatures");
    }

    Tensor output(input.shape());
    float* outPtr = output.rawData();
    const float* inPtr = input.rawData();
    const float* gammaPtr = gamma_.rawData();
    const float* betaPtr = beta_.rawData();

    if (training_) {
        // 1. Compute batch mean: shape [1, features]
        mean_ = Tensor({1, features});
        float* meanPtr = mean_.rawData();
        mean_.fill(0.0f);
        for (int i = 0; i < batchSize; ++i) {
            for (int j = 0; j < features; ++j) {
                meanPtr[j] += inPtr[i * features + j];
            }
        }
        for (int j = 0; j < features; ++j) {
            meanPtr[j] /= static_cast<float>(batchSize);
        }

        // 2. Compute batch variance: shape [1, features]
        var_ = Tensor({1, features});
        float* varPtr = var_.rawData();
        var_.fill(0.0f);
        for (int i = 0; i < batchSize; ++i) {
            for (int j = 0; j < features; ++j) {
                float diff = inPtr[i * features + j] - meanPtr[j];
                varPtr[j] += diff * diff;
            }
        }
        for (int j = 0; j < features; ++j) {
            varPtr[j] /= static_cast<float>(batchSize);
        }

        // 3. Compute stdInv: shape [1, features]
        stdInv_ = Tensor({1, features});
        float* stdInvPtr = stdInv_.rawData();
        for (int j = 0; j < features; ++j) {
            stdInvPtr[j] = 1.0f / std::sqrt(varPtr[j] + eps_);
        }

        // 4. Compute xHat: shape [batchSize, features]
        xHat_ = Tensor(input.shape());
        float* xHatPtr = xHat_.rawData();
        for (int i = 0; i < batchSize; ++i) {
            for (int j = 0; j < features; ++j) {
                xHatPtr[i * features + j] = (inPtr[i * features + j] - meanPtr[j]) * stdInvPtr[j];
            }
        }

        // 5. Update running stats
        float* runMeanPtr = runningMean_.rawData();
        float* runVarPtr = runningVar_.rawData();
        for (int j = 0; j < features; ++j) {
            runMeanPtr[j] = (1.0f - momentum_) * runMeanPtr[j] + momentum_ * meanPtr[j];
            runVarPtr[j] = (1.0f - momentum_) * runVarPtr[j] + momentum_ * varPtr[j];
        }

        // 6. Output = gamma * xHat + beta
        for (int i = 0; i < batchSize; ++i) {
            for (int j = 0; j < features; ++j) {
                outPtr[i * features + j] = gammaPtr[j] * xHatPtr[i * features + j] + betaPtr[j];
            }
        }
    } else {
        // Evaluation Mode: use running Mean and Variance
        const float* runMeanPtr = runningMean_.rawData();
        const float* runVarPtr = runningVar_.rawData();

        std::vector<float> stdInvVal(features);
        for (int j = 0; j < features; ++j) {
            stdInvVal[j] = 1.0f / std::sqrt(runVarPtr[j] + eps_);
        }

        if (GradMode::is_enabled()) {
            xHat_ = Tensor(input.shape());
            float* xHatPtr = xHat_.rawData();
            for (int i = 0; i < batchSize; ++i) {
                for (int j = 0; j < features; ++j) {
                    xHatPtr[i * features + j] = (inPtr[i * features + j] - runMeanPtr[j]) * stdInvVal[j];
                }
            }
        }

        for (int i = 0; i < batchSize; ++i) {
            for (int j = 0; j < features; ++j) {
                float normX = (inPtr[i * features + j] - runMeanPtr[j]) * stdInvVal[j];
                outPtr[i * features + j] = gammaPtr[j] * normX + betaPtr[j];
            }
        }
    }

    if (GradMode::is_enabled()) {
        output.setRequiresGrad(true);
        output.setGradFn(std::make_shared<ModuleBackward>(
            [this](const Tensor& g) { return this->backward(g); },
            input
        ));
    }

    return output;
}

Tensor BatchNorm::backward(const Tensor& gradOutput) {
    int batchSize = gradOutput.shape()[0];
    int features = gradOutput.shape()[1];

    const float* goPtr = gradOutput.rawData();
    const float* xHatPtr = xHat_.rawData();

    // 1. dGamma = sum(go * xHat)
    Tensor dGamma({1, features});
    float* dgPtr = dGamma.rawData();
    dGamma.fill(0.0f);
    for (int i = 0; i < batchSize; ++i) {
        for (int j = 0; j < features; ++j) {
            dgPtr[j] += goPtr[i * features + j] * xHatPtr[i * features + j];
        }
    }

    // 2. dBeta = sum(go)
    Tensor dBeta({1, features});
    float* dbPtr = dBeta.rawData();
    dBeta.fill(0.0f);
    for (int i = 0; i < batchSize; ++i) {
        for (int j = 0; j < features; ++j) {
            dbPtr[j] += goPtr[i * features + j];
        }
    }

    // Accumulate parameter gradients
    if (!gamma_.grad()) {
        gamma_.setGrad(std::make_shared<Tensor>(dGamma));
    } else {
        *gamma_.grad() += dGamma;
    }
    if (!beta_.grad()) {
        beta_.setGrad(std::make_shared<Tensor>(dBeta));
    } else {
        *beta_.grad() += dBeta;
    }

    Tensor gradInput(gradOutput.shape());
    float* dxPtr = gradInput.rawData();
    const float* gammaPtr = gamma_.rawData();

    if (training_) {
        // Training Mode Backward
        const float* stdInvPtr = stdInv_.rawData();
        float invB = 1.0f / static_cast<float>(batchSize);

        for (int i = 0; i < batchSize; ++i) {
            for (int j = 0; j < features; ++j) {
                float term1 = static_cast<float>(batchSize) * goPtr[i * features + j];
                float term2 = dbPtr[j];
                float term3 = xHatPtr[i * features + j] * dgPtr[j];
                dxPtr[i * features + j] = gammaPtr[j] * stdInvPtr[j] * invB * (term1 - term2 - term3);
            }
        }
    } else {
        // Evaluation Mode Backward
        const float* runVarPtr = runningVar_.rawData();
        for (int i = 0; i < batchSize; ++i) {
            for (int j = 0; j < features; ++j) {
                float stdInvVal = 1.0f / std::sqrt(runVarPtr[j] + eps_);
                dxPtr[i * features + j] = goPtr[i * features + j] * gammaPtr[j] * stdInvVal;
            }
        }
    }

    return gradInput;
}

std::vector<Tensor*> BatchNorm::parameters() {
    return {&gamma_, &beta_};
}

std::map<std::string, Tensor*> BatchNorm::namedParameters() {
    return {{"gamma", &gamma_}, {"beta", &beta_}};
}

} // namespace nn