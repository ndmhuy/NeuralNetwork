#include "nn/Loss/MSELoss.hpp"

namespace nn {

Tensor MSELoss::compute(const Tensor& input, const Tensor& target) {
    int N = input.size();
    Tensor lossVal({1});

    float sum_sq = 0.0f;
    const float* inPtr = input.rawData();
    const float* tgtPtr = target.rawData();

    for (int i = 0; i < N; ++i) {
        float diff = inPtr[i] - tgtPtr[i];
        sum_sq += diff * diff;
    }
    lossVal.flat(0) = sum_sq / (2.0f * static_cast<float>(N));

    return lossVal;
}

Tensor MSELoss::gradient(const Tensor& input, const Tensor& target) {
    int N = input.size();
    Tensor gradInput(input.shape());

    const float* inPtr = input.rawData();
    const float* tgtPtr = target.rawData();
    float* gradPtr = gradInput.rawData();

    for (int i = 0; i < N; ++i) {
        gradPtr[i] = (inPtr[i] - tgtPtr[i]) / static_cast<float>(N);
    }

    return gradInput;
}

} // namespace nn
