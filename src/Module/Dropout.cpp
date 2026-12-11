#include "nn/Module/Dropout.hpp"
#include "nn/Autograd/ModuleBackward.hpp"
#include "nn/Autograd/NoGrad.hpp"
#include <random>
#include <cstdint>
#include <stdexcept>

namespace nn {

Dropout::Dropout(float p) : p_(p), mask_({1}) {
    if (p < 0.0f || p >= 1.0f) {
        throw std::invalid_argument("Dropout probability must be in range [0, 1)");
    }
}

Tensor Dropout::forward(const Tensor& input) {
    if (!training_) {
        // During evaluation, Dropout is an identity function.
        return input;
    }

    // Generate random mask of same shape as input.
    // Tensor::empty: every element is written in the loop below, so the
    // constructor's zero-fill would be a wasted pass (see OPTIMIZATION_NOTES,
    // Lesson 6).
    mask_ = Tensor::empty(input.shape());
    float* maskPtr = mask_.rawData();
    int totalSize = input.size();
    float scale = 1.0f / (1.0f - p_);

    // Keep/drop only needs an unbiased coin per element, not a high-quality
    // float in [0,1). uniform_real_distribution<float>(mt19937) costs ~8 ns per
    // draw; comparing a raw xorshift128+ word against a fixed threshold costs
    // ~1 ns and is statistically ample for dropout. Seeded once per thread from
    // std::random_device, as before.
    static thread_local uint64_t rng_s0 = std::mt19937_64(std::random_device{}())();
    static thread_local uint64_t rng_s1 = std::mt19937_64(std::random_device{}())();
    const uint64_t threshold = static_cast<uint64_t>(p_ * 18446744073709551616.0);  // p * 2^64

    for (int i = 0; i < totalSize; ++i) {
        // xorshift128+ (Vigna): passes BigCrush apart from lowest-bit linearity,
        // which the full-word threshold comparison does not touch.
        uint64_t x = rng_s0;
        const uint64_t y = rng_s1;
        rng_s0 = y;
        x ^= x << 23;
        rng_s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
        const uint64_t r = rng_s1 + y;
        maskPtr[i] = (r >= threshold) ? scale : 0.0f;
    }

    Tensor output;
    {
        // Compute element-wise multiplication in NoGrad mode to avoid
        // building extraneous autograd nodes (e.g. MulBackward).
        NoGrad guard;
        output = input * mask_;
    }

    // Register ModuleBackward node to hook into autograd
    if (GradMode::is_enabled()) {
        output.setRequiresGrad(true);
        output.setGradFn(std::make_shared<ModuleBackward>(
            [this](const Tensor& g) { return this->backward(g); },
            input
        ));
    }

    return output;
}

Tensor Dropout::backward(const Tensor& gradOutput) {
    if (!training_) {
        return gradOutput;
    }

    Tensor gradInput;
    {
        // Compute element-wise multiplication in NoGrad mode to avoid
        // building extraneous autograd nodes.
        NoGrad guard;
        gradInput = gradOutput * mask_;
    }

    return gradInput;
}

std::vector<Tensor*> Dropout::parameters() {
    return {}; // Dropout has no learnable parameters
}

std::map<std::string, Tensor*> Dropout::namedParameters() {
    return {}; // Dropout has no learnable parameters
}

} // namespace nn
