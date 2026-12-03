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

inline float payoff(float z, constant Params &p) {
    float terminal = p.forward * exp(p.drift + p.vol * z);
    return max(p.sign * (terminal - p.strike), 0.0f);
}

kernel void gbm(INPUTS) {
    if (i < p.n) out[i] = payoff(x[i], p);
}

// Philox4x32-10. All key increments use unsigned modulo-2^32 arithmetic.
inline uint4 philox(uint4 c, uint2 k) {
    for (uint r = 0; r < 10; ++r) {
        uint a = 0xD2511F53u, b = 0xCD9E8D57u;
        c = uint4(mulhi(b, c.z) ^ c.y ^ k.x, b * c.z,
                  mulhi(a, c.x) ^ c.w ^ k.y, a * c.x);
        k += uint2(0x9E3779B9u, 0xBB67AE85u);
    }
    return c;
}

struct Stream { uint key_lo, key_hi, step, dimension; };

inline float uniform_open(uint x) {
    return (float(x >> 9) + 0.5f) * 0x1p-23f;
}
inline float path_normal(uint path, constant Stream &s) {
    uint4 bits = philox(uint4(path, 0, s.step, s.dimension), uint2(s.key_lo, s.key_hi));
    return sqrt(-2.0f * log(uniform_open(bits.x))) *
           cos(6.283185307179586f * uniform_open(bits.y));
}

#define RNG_INPUTS constant Stream &s [[buffer(0)]], device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], uint i [[thread_position_in_grid]]
kernel void normals_philox(RNG_INPUTS) {
    if (i < p.n) out[i] = path_normal(i, s);
}
kernel void gbm_philox(RNG_INPUTS) {
    if (i < p.n) out[i] = payoff(path_normal(i, s), p);
}
// Test arbitrary 128-bit counters, independently of float conversion.
kernel void philox_vector(constant Stream &s [[buffer(0)]], constant uint4 &counter [[buffer(1)]],
                          device uint4 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) out[0] = philox(counter, uint2(s.key_lo, s.key_hi));
}
