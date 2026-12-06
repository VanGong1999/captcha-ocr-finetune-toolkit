#include <metal_stdlib>
using namespace metal;

// One complete row per threadgroup: 8 SIMD groups x 32 threads, no M5 features.
// Three streaming passes; FP32 stable max subtraction; no atomic operations.
kernel void row_norm_forward(
    const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
    constant long& columns64 [[buffer(2)]], constant long& logarithmic [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    uint columns = uint(columns64);
    ulong base = ulong(row) * ulong(columns);
    float maximum = -INFINITY;
    for (uint c = tid; c < columns; c += 256) maximum = max(maximum, x[base+c]);
    maximum = simd_max(maximum);
    if (lane == 0) partial[simd] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        maximum = simd_max(lane < 8 ? partial[lane] : -INFINITY);
        if (lane == 0) partial[0] = maximum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = partial[0];
    // All threads must finish reading partial[0] before SIMD leaders overwrite it.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint c = tid; c < columns; c += 256) total += exp(x[base+c] - maximum);
    total = simd_sum(total);
    if (lane == 0) partial[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        total = simd_sum(lane < 8 ? partial[lane] : 0.0f);
        if (lane == 0) partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = partial[0];
    for (uint c = tid; c < columns; c += 256) {
        float shifted = x[base+c] - maximum;
        y[base+c] = logarithmic ? shifted - log(total) : exp(shifted) / total;
    }
}

kernel void row_norm_backward(
    const device float* y [[buffer(0)]], const device float* grad [[buffer(1)]],
    device float* dx [[buffer(2)]], constant long& columns64 [[buffer(3)]],
    constant long& logarithmic [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    uint columns = uint(columns64);
    ulong base = ulong(row) * ulong(columns);
    float total = 0.0f;
    for (uint c = tid; c < columns; c += 256)
        total += logarithmic ? grad[base+c] : grad[base+c] * y[base+c];
    total = simd_sum(total);
    if (lane == 0) partial[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        total = simd_sum(lane < 8 ? partial[lane] : 0.0f);
        if (lane == 0) partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = partial[0];
    for (uint c = tid; c < columns; c += 256)
        dx[base+c] = logarithmic ? grad[base+c] - exp(y[base+c]) * total
                                : y[base+c] * (grad[base+c] - total);
}

// Greedy CTC needs one class index and its normalized confidence per timestep.
// Avoid materializing/copying B*T*C probabilities; retain softmax semantics.
kernel void row_softmax_top1(
    const device float* x [[buffer(0)]], device float* probabilities [[buffer(1)]],
    device long* indices [[buffer(2)]], constant long& columns64 [[buffer(3)]],
    device int* ambiguous [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    threadgroup uint index_partial[8];
    threadgroup uint ambiguous_partial[8];
    uint columns = uint(columns64);
    ulong base = ulong(row) * ulong(columns);
    float maximum = -INFINITY;
    for (uint c = tid; c < columns; c += 256) maximum = max(maximum, x[base+c]);
    maximum = simd_max(maximum);
    if (lane == 0) partial[simd] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        maximum = simd_max(lane < 8 ? partial[lane] : -INFINITY);
        if (lane == 0) partial[0] = maximum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    uint first = 0xffffffff;
    uint uncertain = 0;
    for (uint c = tid; c < columns; c += 256) {
        float value=x[base+c];
        total += exp(value-maximum);
        if (value == maximum) first=min(first,uint(c));
        if (value != maximum && abs(value-maximum)<=1e-4f) uncertain=1;
    }
    total = simd_sum(total);first=simd_min(first);uncertain=simd_max(uncertain);
    if (lane == 0) {partial[simd]=total;index_partial[simd]=first;ambiguous_partial[simd]=uncertain;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        total=simd_sum(lane < 8 ? partial[lane] : 0.0f);
        first=simd_min(lane < 8 ? index_partial[lane] : 0xffffffff);
        uncertain=simd_max(lane < 8 ? ambiguous_partial[lane] : 0u);
        if (lane == 0) {
            probabilities[row]=1.0f/total;
            // NaN/+inf/all -inf inputs produce all-NaN native softmax: argmax=0.
            indices[row]=isnan(total) ? 0 : long(first);
            ambiguous[row]=(isnan(total) || uncertain) ? 1 : 0;
        }
    }
}
