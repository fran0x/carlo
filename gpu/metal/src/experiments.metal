#include <metal_stdlib>
using namespace metal;

struct Params { uint n; float forward, strike, drift, vol, sign; };

#define INPUTS device const float *x [[buffer(0)]], device const float *y [[buffer(1)]], device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], uint i [[thread_position_in_grid]]

kernel void add(INPUTS) { if (i < p.n) out[i] = x[i] + y[i]; }
kernel void saxpy(INPUTS) { if (i < p.n) out[i] = fma(2.5f, x[i], y[i]); }
kernel void copy_values(INPUTS) { if (i < p.n) out[i] = x[i]; }

inline float chain(float v) {
    for (uint j = 0; j < 64; ++j) v = fma(v, 0.99f, 0.03125f);
    return v;
}
kernel void compute(INPUTS) { if (i < p.n) out[i] = chain(x[i]); }
kernel void alternating(INPUTS) {
    if (i < p.n) out[i] = (i & 1) ? chain(x[i]) : x[i];
}
kernel void contiguous(INPUTS) {
    if (i < p.n) out[i] = (i >= p.n / 2) ? chain(x[i]) : x[i];
}

kernel void group_sum(INPUTS, threadgroup float *scratch [[threadgroup(0)]],
    uint lane [[thread_index_in_threadgroup]], uint size [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    scratch[lane] = i < p.n ? x[i] : 0;
    for (uint stride = size / 2; stride; stride /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) scratch[lane] += scratch[lane + stride];
    }
    if (lane == 0) out[group] = scratch[0];
}

kernel void gbm(INPUTS) {
    if (i < p.n) {
        float terminal = p.forward * exp(p.drift + p.vol * x[i]);
        out[i] = max(p.sign * (terminal - p.strike), 0.0f);
    }
}
