#include "nn/Optim/Adam.hpp"
#include "nn/Core/ThreadPool.hpp"
#include <cmath>
#include <arm_neon.h>

namespace nn {

Adam::Adam(float lr, float beta1, float beta2, float eps)
    : Optimizer(lr), beta1_(beta1), beta2_(beta2), eps_(eps) {}

void Adam::step(const std::vector<Tensor*>& parameters) {
    if (parameters.empty()) return;
    t_++;

    // Lazy-initialize moment buffers on first call
    if (m_.empty()) {
        for (auto* param : parameters) {
            Tensor m(param->shape());
            m.fill(0.0f);
            m_.push_back(std::move(m));

            Tensor v(param->shape());
            v.fill(0.0f);
            v_.push_back(std::move(v));
        }
    }

    // Compute bias corrections
    float biasCorrection1 = 1.0f - std::pow(beta1_, t_);
    float biasCorrection2 = 1.0f - std::pow(beta2_, t_);

    for (size_t i = 0; i < parameters.size(); ++i) {
        Tensor* param = parameters[i];
        if (!param->grad()) continue;
        Tensor* grad = param->grad().get();

        float* pData = param->rawData();
        const float* gData = grad->rawData();
        float* mData = m_[i].rawData();
        float* vData = v_[i].rawData();
        int totalSize = param->size();

        float lr = lr_;
        float b1 = beta1_;
        float b2 = beta2_;
        float eps = eps_;

        ThreadPool::instance().parallelFor(0, totalSize, [=](int start, int end) {
            int j = start;
#ifdef __ARM_NEON
            float32x4_t b1_v = vdupq_n_f32(b1);
            float32x4_t one_minus_b1_v = vdupq_n_f32(1.0f - b1);
            float32x4_t b2_v = vdupq_n_f32(b2);
            float32x4_t one_minus_b2_v = vdupq_n_f32(1.0f - b2);
            float32x4_t lr_v = vdupq_n_f32(lr);
            float32x4_t eps_v = vdupq_n_f32(eps);
            float32x4_t bc1_v = vdupq_n_f32(biasCorrection1);
            float32x4_t bc2_v = vdupq_n_f32(biasCorrection2);

            for (; j + 3 < end; j += 4) {
                // Load m, v, grad, param
                float32x4_t m_v = vld1q_f32(&mData[j]);
                float32x4_t v_v = vld1q_f32(&vData[j]);
                float32x4_t g_v = vld1q_f32(&gData[j]);
                float32x4_t p_v = vld1q_f32(&pData[j]);

                // m = b1 * m + (1 - b1) * g
                m_v = vaddq_f32(vmulq_f32(b1_v, m_v), vmulq_f32(one_minus_b1_v, g_v));
                vst1q_f32(&mData[j], m_v);

                // v = b2 * v + (1 - b2) * g^2
                v_v = vaddq_f32(vmulq_f32(b2_v, v_v), vmulq_f32(one_minus_b2_v, vmulq_f32(g_v, g_v)));
                vst1q_f32(&vData[j], v_v);

                // m_hat = m / biasCorrection1
                float32x4_t m_hat = vdivq_f32(m_v, bc1_v);
                // v_hat = v / biasCorrection2
                float32x4_t v_hat = vdivq_f32(v_v, bc2_v);

                // param -= lr * m_hat / (sqrt(v_hat) + eps)
                float32x4_t sqrt_v = vsqrtq_f32(v_hat);
                float32x4_t update = vdivq_f32(vmulq_f32(lr_v, m_hat), vaddq_f32(sqrt_v, eps_v));
                p_v = vsubq_f32(p_v, update);
                vst1q_f32(&pData[j], p_v);
            }
#endif
            for (; j < end; ++j) {
                mData[j] = b1 * mData[j] + (1.0f - b1) * gData[j];
                vData[j] = b2 * vData[j] + (1.0f - b2) * gData[j] * gData[j];
                float m_hat = mData[j] / biasCorrection1;
                float v_hat = vData[j] / biasCorrection2;
                pData[j] -= lr * m_hat / (std::sqrt(v_hat) + eps);
            }
        });
    }
}

} // namespace nn
