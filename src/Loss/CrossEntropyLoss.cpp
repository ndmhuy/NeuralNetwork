#include "nn/Loss/CrossEntropyLoss.hpp"
#include <cmath>

namespace nn {

Tensor CrossEntropyLoss::compute(const Tensor& input, const Tensor& target) {
    int batchSize = input.shape()[0];
    Tensor lossVal({1});

    float sum = 0.0f;
    const float* inPtr = input.rawData();
    const float* tgtPtr = target.rawData();
    const float eps = 1e-7f;

    for (int i = 0; i < input.size(); ++i) {
        if (tgtPtr[i] > 0.5f) {
            sum -= std::log(inPtr[i] + eps);
        }
    }
    lossVal.flat(0) = sum / static_cast<float>(batchSize);

    return lossVal;
}

Tensor CrossEntropyLoss::gradient(const Tensor& input, const Tensor& target) {
    int batchSize = input.shape()[0];
    Tensor gradInput(input.shape());

    const float* inPtr = input.rawData();
    const float* tgtPtr = target.rawData();
    float* gradPtr = gradInput.rawData();
    const float eps = 1e-7f;

    for (int i = 0; i < input.size(); ++i) {
        gradPtr[i] = -tgtPtr[i] / ((inPtr[i] + eps) * static_cast<float>(batchSize));
    }

    return gradInput;
}

} // namespace nn
