#include "nn/Loss/CrossEntropyLoss.hpp"
#include "nn/Autograd/ModuleBackward.hpp"
#include "nn/Autograd/NoGrad.hpp"
#include <cmath>
#include <stdexcept>

namespace nn {

Tensor CrossEntropyLoss::forward(const Tensor& input, const Tensor& target) {
    if (input.shape() != target.shape()) {
        throw std::invalid_argument("CrossEntropyLoss: Input and target shapes must match");
    }

    int batchSize = input.shape()[0];
    int numClasses = input.shape()[1];
    Tensor loss({1});

    float sum = 0.0f;
    const float* inPtr = input.rawData();
    const float* tgtPtr = target.rawData();
    const float eps = 1e-7f;

    // L = - (1 / B) * sum(Y * log(yHat + eps))
    for (int i = 0; i < input.size(); ++i) {
        if (tgtPtr[i] > 0.5f) {  // Only sum terms where target is 1 (or close to it)
            sum -= std::log(inPtr[i] + eps);
        }
    }
    loss.flat(0) = sum / static_cast<float>(batchSize);

    if (GradMode::is_enabled() && (input.requiresGrad() || target.requiresGrad())) {
        loss.setRequiresGrad(true);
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

Tensor CrossEntropyLoss::backward(const Tensor& input, const Tensor& target, const Tensor& gradOutput) {
    int batchSize = input.shape()[0];
    Tensor gradInput(input.shape());

    const float* inPtr = input.rawData();
    const float* tgtPtr = target.rawData();
    float* gradPtr = gradInput.rawData();
    float go = gradOutput.flat(0);
    const float eps = 1e-7f;

    float factor = go / static_cast<float>(batchSize);

    // dL/dInput = - target / (input + eps) * (gradOutput / batchSize)
    for (int i = 0; i < input.size(); ++i) {
        gradPtr[i] = -tgtPtr[i] / (inPtr[i] + eps) * factor;
    }

    return gradInput;
}

} // namespace nn
