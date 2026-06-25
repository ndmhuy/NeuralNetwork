#include "nn/Optim/SGD.hpp"

namespace nn {

SGD::SGD(float lr, float momentum) : Optimizer(lr), momentum_(momentum) {
}

void SGD::step(const std::vector<std::pair<Tensor*, Tensor*>>& parameters) {
    // TODO: Implement SGD step, optionally with momentum
    // v = momentum * v + grad
    // p = p - lr * v
}

} // namespace nn
