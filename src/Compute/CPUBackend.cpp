#include "nn/Compute/CPUBackend.hpp"
#include "nn/Core/ThreadPool.hpp"
#include <arm_neon.h>
#include <cmath>

namespace nn {

// ── Singleton ──
CPUBackend& CPUBackend::instance() {
    static CPUBackend backend;
    return backend;
}

// ── Element-wise arithmetic ──

void CPUBackend::add(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, b, out](int start, int end) {
        int i = start;
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            float32x4_t vb = vld1q_f32(&b[i]);
            vst1q_f32(&out[i], vaddq_f32(va, vb));
        }
        for (; i < end; ++i) {
            out[i] = a[i] + b[i];
        }
    });
}

void CPUBackend::sub(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, b, out](int start, int end) {
        int i = start;
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            float32x4_t vb = vld1q_f32(&b[i]);
            vst1q_f32(&out[i], vsubq_f32(va, vb));
        }
        for (; i < end; ++i) {
            out[i] = a[i] - b[i];
        }
    });
}

void CPUBackend::mul(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, b, out](int start, int end) {
        int i = start;
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            float32x4_t vb = vld1q_f32(&b[i]);
            vst1q_f32(&out[i], vmulq_f32(va, vb));
        }
        for (; i < end; ++i) {
            out[i] = a[i] * b[i];
        }
    });
}

void CPUBackend::div(std::span<const float> a, std::span<const float> b, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, b, out](int start, int end) {
        int i = start;
#if defined(__aarch64__)
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            float32x4_t vb = vld1q_f32(&b[i]);
            vst1q_f32(&out[i], vdivq_f32(va, vb));
        }
#else
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            float32x4_t vb = vld1q_f32(&b[i]);
            float32x4_t rec = vrecpeq_f32(vb);
            rec = vmulq_f32(vrecpsq_f32(vb, rec), rec);
            vst1q_f32(&out[i], vmulq_f32(va, rec));
        }
#endif
        for (; i < end; ++i) {
            out[i] = a[i] / b[i];
        }
    });
}

// ── Scalar operations ──

void CPUBackend::scalarMul(std::span<const float> a, float s, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, s, out](int start, int end) {
        int i = start;
        float32x4_t vs = vdupq_n_f32(s);
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            vst1q_f32(&out[i], vmulq_f32(va, vs));
        }
        for (; i < end; ++i) {
            out[i] = a[i] * s;
        }
    });
}

void CPUBackend::scalarAdd(std::span<const float> a, float s, std::span<float> out) {
    int n = a.size();
    ThreadPool::instance().parallelFor(0, n, [a, s, out](int start, int end) {
        int i = start;
        float32x4_t vs = vdupq_n_f32(s);
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&a[i]);
            vst1q_f32(&out[i], vaddq_f32(va, vs));
        }
        for (; i < end; ++i) {
            out[i] = a[i] + s;
        }
    });
}

// ── Matrix multiplication ──

void CPUBackend::matmul(std::span<const float> A, std::span<const float> B, std::span<float> C, int M, int K, int N) {
    ThreadPool::instance().parallelFor(0, M * N, [C](int start, int end) {
        for (int i = start; i < end; ++i) {
            C[i] = 0.0f;
        }
    });

    constexpr int TILE = 32;
    ThreadPool::instance().parallelFor(0, M, [A, B, C, M, K, N, TILE](int start, int end) {
        for (int i0 = start; i0 < end; i0 += TILE) {
            for (int k0 = 0; k0 < K; k0 += TILE) {
                for (int j0 = 0; j0 < N; j0 += TILE) {
                    int i_end = std::min(i0 + TILE, end);
                    int k_end = std::min(k0 + TILE, K);
                    int j_end = std::min(j0 + TILE, N);
                    
                    for (int i = i0; i < i_end; ++i) {
                        for (int k = k0; k < k_end; ++k) {
                            float a_ik = A[i * K + k];
                            float32x4_t va = vdupq_n_f32(a_ik);
                            int j = j0;
                            for (; j + 3 < j_end; j += 4) {
                                float32x4_t vb = vld1q_f32(&B[k * N + j]);
                                float32x4_t vc = vld1q_f32(&C[i * N + j]);
                                vc = vfmaq_f32(vc, vb, va);
                                vst1q_f32(&C[i * N + j], vc);
                            }
                            for (; j < j_end; ++j) {
                                C[i * N + j] += a_ik * B[k * N + j];
                            }
                        }
                    }
                }
            }
        }
    });
}

// ── Activations ──

void CPUBackend::relu(std::span<const float> in, std::span<float> out) {
    int n = in.size();
    ThreadPool::instance().parallelFor(0, n, [in, out](int start, int end) {
        int i = start;
        float32x4_t zero = vdupq_n_f32(0.0f);
        for (; i + 3 < end; i += 4) {
            float32x4_t va = vld1q_f32(&in[i]);
            vst1q_f32(&out[i], vmaxq_f32(va, zero));
        }
        for (; i < end; ++i) {
            out[i] = in[i] > 0.0f ? in[i] : 0.0f;
        }
    });
}

void CPUBackend::reluBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    int n = in.size();
    ThreadPool::instance().parallelFor(0, n, [in, gradOut, gradIn](int start, int end) {
        int i = start;
        float32x4_t zero = vdupq_n_f32(0.0f);
        for (; i + 3 < end; i += 4) {
            float32x4_t v_in = vld1q_f32(&in[i]);
            float32x4_t v_go = vld1q_f32(&gradOut[i]);
            uint32x4_t mask = vcgtq_f32(v_in, zero);
            vst1q_f32(&gradIn[i], vbslq_f32(mask, v_go, zero));
        }
        for (; i < end; ++i) {
            gradIn[i] = in[i] > 0.0f ? gradOut[i] : 0.0f;
        }
    });
}

void CPUBackend::sigmoid(std::span<const float> in, std::span<float> out) {
    int n = in.size();
    ThreadPool::instance().parallelFor(0, n, [in, out](int start, int end) {
        for (int i = start; i < end; ++i) {
            out[i] = 1.0f / (1.0f + std::exp(-in[i]));
        }
    });
}

void CPUBackend::sigmoidBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    int n = in.size();
    ThreadPool::instance().parallelFor(0, n, [in, gradOut, gradIn](int start, int end) {
        for (int i = start; i < end; ++i) {
            float s = 1.0f / (1.0f + std::exp(-in[i]));
            gradIn[i] = gradOut[i] * s * (1.0f - s);
        }
    });
}

void CPUBackend::tanh(std::span<const float> in, std::span<float> out) {
    int n = in.size();
    ThreadPool::instance().parallelFor(0, n, [in, out](int start, int end) {
        for (int i = start; i < end; ++i) {
            out[i] = std::tanh(in[i]);
        }
    });
}

void CPUBackend::tanhBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn) {
    int n = in.size();
    ThreadPool::instance().parallelFor(0, n, [in, gradOut, gradIn](int start, int end) {
        for (int i = start; i < end; ++i) {
            float t = std::tanh(in[i]);
            gradIn[i] = gradOut[i] * (1.0f - t * t);
        }
    });
}

void CPUBackend::softmax(std::span<const float> in, std::span<float> out, int numClasses) {
    int batchSize = in.size() / numClasses;
    ThreadPool::instance().parallelFor(0, batchSize, [in, out, numClasses](int start, int end) {
        for (int i = start; i < end; ++i) {
            int offset = i * numClasses;
            float maxVal = in[offset];
            for (int j = 1; j < numClasses; ++j) {
                if (in[offset + j] > maxVal) maxVal = in[offset + j];
            }
            float sumExp = 0.0f;
            for (int j = 0; j < numClasses; ++j) {
                float e = std::exp(in[offset + j] - maxVal);
                out[offset + j] = e;
                sumExp += e;
            }
            for (int j = 0; j < numClasses; ++j) {
                out[offset + j] /= sumExp;
            }
        }
    });
}

void CPUBackend::softmaxBackward(std::span<const float> in, std::span<const float> gradOut, std::span<float> gradIn, int numClasses) {
    int batchSize = in.size() / numClasses;
    ThreadPool::instance().parallelFor(0, batchSize, [in, gradOut, gradIn, numClasses](int start, int end) {
        for (int i = start; i < end; ++i) {
            int offset = i * numClasses;
            float dot = 0.0f;
            for (int j = 0; j < numClasses; ++j) {
                dot += gradOut[offset + j] * in[offset + j];
            }
            for (int j = 0; j < numClasses; ++j) {
                gradIn[offset + j] = in[offset + j] * (gradOut[offset + j] - dot);
            }
        }
    });
}

}  // namespace nn
