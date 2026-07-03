#include "nn/Optim/SGD.hpp"
#include "nn/Compute/CPUBackend.hpp"

namespace nn {

SGD::SGD(float lr, float momentum) : Optimizer(lr), momentum_(momentum) {}

// ── SGD Step ──
// In the C# Perceptron project (SGD.cs), the step was simply:
//   param.SubInPlace(grad, learningRate)   → param -= lr * grad
//   grad.SubInPlace(grad, 1.0)             → grad = 0 (zeroing)
//
// Here we expand this to support optional momentum:
//   Without momentum (momentum_ == 0):
//     param = param - lr * grad
//   With momentum:
//     velocity = momentum * velocity + grad
//     param = param - lr * velocity
//
// Momentum adds inertia to the updates, helping SGD cross flat regions
// and oscillate less in narrow valleys. This is standard in PyTorch's
// torch.optim.SGD implementation.

void SGD::step(const std::vector<Tensor*>& parameters) {
    // Lazy-initialize velocity buffers on first call
    if (momentum_ > 0.0f && velocities_.empty()) {
        for (auto* param : parameters) {
            velocities_.push_back(Tensor(param->shape()));
            // velocities start as zeros (from Tensor zero-fill constructor)
        }
    }
 
    for (int i = 0; i < static_cast<int>(parameters.size()); ++i) {
        Tensor* param = parameters[i];
        if (!param->grad()) continue;
        Tensor* grad = param->grad().get();
 
        if (momentum_ > 0.0f) {
            // velocity = momentum * velocity + grad
            Tensor& vel = velocities_[i];
            vel = vel * momentum_ + *grad;
            // param = param - lr * velocity
            *param -= vel * lr_;
        } else {
            // Simple SGD: param = param - lr * grad
            *param -= *grad * lr_;
        }
    }
}

}  // namespace nn
