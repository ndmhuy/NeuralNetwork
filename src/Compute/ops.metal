#include <metal_stdlib>
using namespace metal;

// ── Element-Wise Array Addition ──
// out[id] = inA[id] + inB[id]
kernel void add_arrays(
    // [[buffer(0)]], [[buffer(1)]], [[buffer(2)]]: Bindings to CPU-sent buffers.
    device const float* inA [[buffer(0)]],
    device const float* inB [[buffer(1)]],
    device float* out [[buffer(2)]],
    // [[buffer(3)]]: Scalar size N. Binds as constant reference.
    constant uint& n [[buffer(3)]],
    // [[thread_position_in_grid]]: Gives the 1D global thread index 'id' (from 0 to GridSize-1).
    uint id [[thread_position_in_grid]]
) {
    // Prevent out-of-bounds access. The grid size is usually a multiple of 
    // threadgroup size, which can be slightly larger than the actual array size 'n'.
    if (id < n) {
        out[id] = inA[id] + inB[id];
    }
}

// ── Element-Wise Array Subtraction ──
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

// ── Element-Wise Array Multiplication (Hadamard Product) ──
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

// ── Element-Wise Array Division ──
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

// ── Element-Wise Scalar Multiplication ──
// out[id] = inA[id] * scalar
kernel void scalar_mul_array(
    device const float* inA [[buffer(0)]],
    // [[buffer(1)]]: Binds the float scalar value.
    constant float& scalar [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id < n) {
        out[id] = inA[id] * scalar;
    }
}

// ── Element-Wise Scalar Addition ──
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

// ── Atomic Add Float Helper (Compare-and-Swap) ──
// GPUs do not natively support atomic floating-point additions.
// To sum values across threads (e.g., loss accumulation) without race conditions:
// We use a Compare-and-Swap (CAS) loop using atomic integers.
inline void atomic_add_float(device atomic_uint* addr, float val) {
    // 1. Read the current bits at the memory address as an unsigned int.
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    uint desired;
    do {
        // 2. Interpret the raw bits as a float (using as_type<float>).
        float f_expected = as_type<float>(expected);
        // 3. Add the new value, then cast the resulting float bits back to a uint.
        desired = as_type<uint>(f_expected + val);
        
        // 4. atomic_compare_exchange_weak_explicit:
        //    Compares the current value in memory with 'expected'.
        //    If they match, it means no other thread updated the memory in the meantime;
        //    it writes 'desired' to memory and returns true (loop terminates).
        //    If they mismatch, it updates 'expected' with the new memory content and returns false.
        //    The loop repeats with the updated value until success.
    } while (!atomic_compare_exchange_weak_explicit(addr, &expected, desired, memory_order_relaxed, memory_order_relaxed));
}

// ── SGD Step Optimizer Kernel ──
// Updates weights: param -= lr * velocity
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
        // Update velocity: v_t = momentum * v_{t-1} + g_t
        velocity[id] = momentum * velocity[id] + grad[id];
        param[id] -= lr * velocity[id];
    } else {
        // Vanilla SGD: param = param - lr * grad
        param[id] -= lr * grad[id];
    }
}

// ── Adam Step Optimizer Kernel ──
// Updates weights: param -= lr * m_hat / (sqrt(v_hat) + eps)
kernel void adam_step(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* m [[buffer(2)]], // First moment buffer (running mean)
    device float* v [[buffer(3)]], // Second moment buffer (running uncentered variance)
    constant float& lr [[buffer(4)]],
    constant float& b1 [[buffer(5)]], // Beta 1
    constant float& b2 [[buffer(6)]], // Beta 2
    constant float& eps [[buffer(7)]],
    constant float& bc1 [[buffer(8)]], // Bias correction term 1 (1.0 - beta1^t)
    constant float& bc2 [[buffer(9)]], // Bias correction term 2 (1.0 - beta2^t)
    constant uint& n [[buffer(10)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    // Update biased first moment estimate
    m[id] = b1 * m[id] + (1.0f - b1) * grad[id];
    // Update biased second raw moment estimate
    v[id] = b2 * v[id] + (1.0f - b2) * grad[id] * grad[id];
    
    // Compute bias-corrected first moment estimate
    float m_hat = m[id] / bc1;
    // Compute bias-corrected second raw moment estimate
    float v_hat = v[id] / bc2;
    
    // Update weights
    param[id] -= lr * m_hat / (sqrt(v_hat) + eps);
}

// ── MSE Loss Accumulation Kernel ──
kernel void mse_loss(
    device const float* pred [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device atomic_uint* loss [[buffer(2)]], // Shared atomic variable to sum losses
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    float diff = pred[id] - target[id];
    float sq_diff = diff * diff;
    
    // Thread-safe addition into the accumulator
    atomic_add_float(loss, sq_diff);
}

// ── MSE Loss Gradient Kernel ──
// grad[id] = (pred[id] - target[id]) * 2 / N
kernel void mse_loss_grad(
    device const float* pred [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device float* grad [[buffer(2)]],
    constant float& invN [[buffer(3)]], // Precomputed 2.0 / N
    constant uint& n [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    grad[id] = (pred[id] - target[id]) * invN;
}

// ── Cross Entropy Loss Accumulation Kernel ──
kernel void cross_entropy_loss(
    device const float* pred [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device atomic_uint* loss [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    // Only accumulate for the active class label (one-hot target vector)
    if (target[id] > 0.5f) {
        float val = -log(pred[id] + eps);
        atomic_add_float(loss, val);
    }
}

// ── Cross Entropy Loss Gradient Kernel ──
kernel void cross_entropy_loss_grad(
    device const float* pred [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device float* grad [[buffer(2)]],
    constant float& invB [[buffer(3)]], // Precomputed 1.0 / batch_size
    constant float& eps [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    grad[id] = -target[id] * invB / (pred[id] + eps);
}

// ── Batch Normalization Stats Computation Kernel ──
// Calculates the mean, variance, and inverse standard deviation for each feature.
// Here, the thread dimension is mapped to features: each thread handles a single feature channel (fid).
kernel void batch_norm_stats(
    device const float* in [[buffer(0)]],
    device float* mean [[buffer(1)]],
    device float* var [[buffer(2)]],
    device float* stdInv [[buffer(3)]],
    device float* runMean [[buffer(4)]],
    device float* runVar [[buffer(5)]],
    constant uint& batch [[buffer(6)]],      // Batch size
    constant uint& features [[buffer(7)]],   // Number of feature channels
    constant float& eps [[buffer(8)]],
    constant float& momentum [[buffer(9)]],
    uint fid [[thread_position_in_grid]]     // Thread position maps to feature channel index
) {
    if (fid >= features) return;

    // 1. Calculate sum of values for channel 'fid' across all items in the batch
    float sum = 0.0f;
    for (uint i = 0; i < batch; ++i) {
        sum += in[i * features + fid];
    }
    float m = sum / batch;
    mean[fid] = m;

    // 2. Calculate variance for channel 'fid'
    float sq_sum = 0.0f;
    for (uint i = 0; i < batch; ++i) {
        float diff = in[i * features + fid] - m;
        sq_sum += diff * diff;
    }
    float v = sq_sum / batch;
    var[fid] = v;

    // 3. Compute inverse standard deviation: 1 / sqrt(var + eps)
    stdInv[fid] = 1.0f / sqrt(v + eps);

    // 4. Update running statistics for inference phase
    runMean[fid] = (1.0f - momentum) * runMean[fid] + momentum * m;
    runVar[fid] = (1.0f - momentum) * runVar[fid] + momentum * v;
}

// ── Batch Normalization Eval Stats Setup Kernel ──
// Pre-calculates 1.0 / sqrt(runVar + eps) for inference (eval mode).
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

// ── Batch Normalization Forward Pass Kernel ──
// out[id] = gamma[fid] * xHat[id] + beta[fid]
kernel void batch_norm_forward(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    device const float* mean [[buffer(2)]],
    device const float* stdInv [[buffer(3)]],
    device float* xHat [[buffer(4)]],      // Stores normalized outputs for backward pass
    device const float* gamma [[buffer(5)]],
    device const float* beta [[buffer(6)]],
    constant uint& features [[buffer(7)]],
    constant uint& n [[buffer(8)]],        // Total tensor elements (batch_size * features)
    uint id [[thread_position_in_grid]]    // Flattened element index
) {
    if (id >= n) return;
    uint fid = id % features; // Map flat index to its feature channel index
    
    float m = mean[fid];
    float si = stdInv[fid];
    float xh = (in[id] - m) * si; // Normalize input element
    
    xHat[id] = xh;
    out[id] = gamma[fid] * xh + beta[fid]; // Scale and shift
}

// ── BatchNorm Backward Stats Accumulation Kernel ──
// Accumulates dGamma and dBeta gradients over the batch dimension.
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

// ── BatchNorm Backward Gradient (Training Mode) Kernel ──
// Computes gradient with respect to inputs (gradIn) during training.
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

// ── BatchNorm Backward Gradient (Evaluation Mode) Kernel ──
// Computes gradient with respect to inputs (gradIn) during inference (eval).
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
