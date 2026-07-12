#include <metal_stdlib>
using namespace metal;

kernel void add_arrays(
    device const float* inA [[buffer(0)]],
    device const float* inB [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id < n) {
        out[id] = inA[id] + inB[id];
    }
}

kernel void sub_arrays(
    device const float* inA [[buffer(0)]],
    device const float* inB [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id < n) {
        out[id] = inA[id] - inB[id];
    }
}

kernel void mul_arrays(
    device const float* inA [[buffer(0)]],
    device const float* inB [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id < n) {
        out[id] = inA[id] * inB[id];
    }
}

kernel void div_arrays(
    device const float* inA [[buffer(0)]],
    device const float* inB [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id < n) {
        out[id] = inA[id] / inB[id];
    }
}

kernel void scalar_mul_array(
    device const float* inA [[buffer(0)]],
    constant float& scalar [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id < n) {
        out[id] = inA[id] * scalar;
    }
}

kernel void scalar_add_array(
    device const float* inA [[buffer(0)]],
    constant float& scalar [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id < n) {
        out[id] = inA[id] + scalar;
    }
}

// ── Atomic Add Float Helper ──
inline void atomic_add_float(device atomic_uint* addr, float val) {
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    uint desired;
    do {
        float f_expected = as_type<float>(expected);
        desired = as_type<uint>(f_expected + val);
    } while (!atomic_compare_exchange_weak_explicit(addr, &expected, desired, memory_order_relaxed, memory_order_relaxed));
}

// ── Optimizer Kernels ──

kernel void sgd_step(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* velocity [[buffer(2)]],
    constant float& lr [[buffer(3)]],
    constant float& momentum [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    if (momentum > 0.0f) {
        velocity[id] = momentum * velocity[id] + grad[id];
        param[id] -= lr * velocity[id];
    } else {
        param[id] -= lr * grad[id];
    }
}

kernel void adam_step(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* m [[buffer(2)]],
    device float* v [[buffer(3)]],
    constant float& lr [[buffer(4)]],
    constant float& b1 [[buffer(5)]],
    constant float& b2 [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant float& bc1 [[buffer(8)]],
    constant float& bc2 [[buffer(9)]],
    constant uint& n [[buffer(10)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    m[id] = b1 * m[id] + (1.0f - b1) * grad[id];
    v[id] = b2 * v[id] + (1.0f - b2) * grad[id] * grad[id];
    float m_hat = m[id] / bc1;
    float v_hat = v[id] / bc2;
    param[id] -= lr * m_hat / (sqrt(v_hat) + eps);
}

// ── Loss Kernels ──

kernel void mse_loss(
    device const float* pred [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device atomic_uint* loss [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    float diff = pred[id] - target[id];
    float sq_diff = diff * diff;
    atomic_add_float(loss, sq_diff);
}

kernel void mse_loss_grad(
    device const float* pred [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device float* grad [[buffer(2)]],
    constant float& invN [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    grad[id] = (pred[id] - target[id]) * invN;
}

kernel void cross_entropy_loss(
    device const float* pred [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device atomic_uint* loss [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    if (target[id] > 0.5f) {
        float val = -log(pred[id] + eps);
        atomic_add_float(loss, val);
    }
}

kernel void cross_entropy_loss_grad(
    device const float* pred [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device float* grad [[buffer(2)]],
    constant float& invB [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    grad[id] = -target[id] * invB / (pred[id] + eps);
}

// ── BatchNorm Kernels ──

kernel void batch_norm_stats(
    device const float* in [[buffer(0)]],
    device float* mean [[buffer(1)]],
    device float* var [[buffer(2)]],
    device float* stdInv [[buffer(3)]],
    device float* runMean [[buffer(4)]],
    device float* runVar [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    constant uint& features [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    constant float& momentum [[buffer(9)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= features) return;

    float sum = 0.0f;
    for (uint i = 0; i < batch; ++i) {
        sum += in[i * features + fid];
    }
    float m = sum / batch;
    mean[fid] = m;

    float sq_sum = 0.0f;
    for (uint i = 0; i < batch; ++i) {
        float diff = in[i * features + fid] - m;
        sq_sum += diff * diff;
    }
    float v = sq_sum / batch;
    var[fid] = v;

    stdInv[fid] = 1.0f / sqrt(v + eps);

    runMean[fid] = (1.0f - momentum) * runMean[fid] + momentum * m;
    runVar[fid] = (1.0f - momentum) * runVar[fid] + momentum * v;
}

kernel void batch_norm_eval_stats(
    device const float* runVar [[buffer(0)]],
    device float* stdInvVal [[buffer(1)]],
    constant float& eps [[buffer(2)]],
    constant uint& features [[buffer(3)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= features) return;
    stdInvVal[fid] = 1.0f / sqrt(runVar[fid] + eps);
}

kernel void batch_norm_forward(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    device const float* mean [[buffer(2)]],
    device const float* stdInv [[buffer(3)]],
    device float* xHat [[buffer(4)]],
    device const float* gamma [[buffer(5)]],
    device const float* beta [[buffer(6)]],
    constant uint& features [[buffer(7)]],
    constant uint& n [[buffer(8)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    uint fid = id % features;
    
    float m = mean[fid];
    float si = stdInv[fid];
    float xh = (in[id] - m) * si;
    
    xHat[id] = xh;
    out[id] = gamma[fid] * xh + beta[fid];
}

kernel void batch_norm_backward_stats(
    device const float* gradOut [[buffer(0)]],
    device const float* xHat [[buffer(1)]],
    device float* dGamma [[buffer(2)]],
    device float* dBeta [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& features [[buffer(5)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= features) return;
    float sum_dg = 0.0f;
    float sum_db = 0.0f;
    for (uint i = 0; i < batch; ++i) {
        uint idx = i * features + fid;
        sum_dg += gradOut[idx] * xHat[idx];
        sum_db += gradOut[idx];
    }
    dGamma[fid] = sum_dg;
    dBeta[fid] = sum_db;
}

kernel void batch_norm_backward_grad(
    device const float* gradOut [[buffer(0)]],
    device const float* xHat [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device const float* stdInv [[buffer(3)]],
    device const float* dGamma [[buffer(4)]],
    device const float* dBeta [[buffer(5)]],
    device float* gradIn [[buffer(6)]],
    constant uint& batch [[buffer(7)]],
    constant uint& features [[buffer(8)]],
    constant uint& n [[buffer(9)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    uint fid = id % features;
    
    float term1 = static_cast<float>(batch) * gradOut[id];
    float term2 = dBeta[fid];
    float term3 = xHat[id] * dGamma[fid];
    
    float invB = 1.0f / batch;
    gradIn[id] = gamma[fid] * stdInv[fid] * invB * (term1 - term2 - term3);
}

kernel void batch_norm_backward_eval_grad(
    device const float* gradOut [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* stdInvVal [[buffer(2)]],
    device float* gradIn [[buffer(3)]],
    constant uint& features [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    uint fid = id % features;
    gradIn[id] = gradOut[id] * gamma[fid] * stdInvVal[fid];
}
