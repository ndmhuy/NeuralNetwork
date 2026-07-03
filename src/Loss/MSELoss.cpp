#include "nn/Loss/MSELoss.hpp"
#include "nn/Autograd/ModuleBackward.hpp"
#include "nn/Autograd/NoGrad.hpp"
#include "nn/Core/Device.hpp"
#include <span>

namespace nn {

Tensor MSELoss::forward(const Tensor& input, const Tensor& target) {
    if (input.shape() != target.shape()) {
        throw std::invalid_argument("MSELoss: Input and target shapes must match");
    }

    int N = input.size();
    Tensor loss({1});
    
    // Evaluate (input - target)^2 / (2 * N) in parallel/SIMD
    // We can do this efficiently using the active backend
    float sum_sq = 0.0f;
    const float* inPtr = input.rawData();
    const float* tgtPtr = target.rawData();
    
    // Eagerly calculate MSE sum of squares
    for (int i = 0; i < N; ++i) {
        float diff = inPtr[i] - tgtPtr[i];
        sum_sq += diff * diff;
    }
    loss.flat(0) = sum_sq / (2.0f * static_cast<float>(N));

    if (GradMode::is_enabled() && (input.requiresGrad() || target.requiresGrad())) {
        loss.setRequiresGrad(true);
        // We capture input and target by cloning them to ensure their values are preserved
        // for the backward pass.
        Tensor in_clone = input.clone();
        Tensor tgt_clone = target.clone();
        
        loss.setGradFn(std::make_shared<ModuleBackward>(
            [this, in_clone, tgt_clone](const Tensor& g) {
                return this->backward(in_clone, tgt_clone, g);
            },
            input
        ));
    }

    return loss;
}

Tensor MSELoss::backward(const Tensor& input, const Tensor& target, const Tensor& gradOutput) {
    int N = input.size();
    Tensor gradInput(input.shape());
    
    const float* inPtr = input.rawData();
    const float* tgtPtr = target.rawData();
    float* gradPtr = gradInput.rawData();
    float go = gradOutput.flat(0); // loss is a scalar, so gradOutput is 1x1

    float factor = go / static_cast<float>(N);
    
    // Compute dL/dInput = (input - target) / N * gradOutput
    // Optimize using activeBackend scalar multiplication if available, or a simple loop
    for (int i = 0; i < N; ++i) {
        gradPtr[i] = (inPtr[i] - tgtPtr[i]) * factor;
    }

    return gradInput;
}

} // namespace nn
