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
