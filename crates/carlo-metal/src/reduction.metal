// Compiled after experiments.metal to share its GBM and Philox functions.
struct Moment { uint n; float mean, m2; };

inline Moment combine(Moment a, Moment b) {
    if (!a.n) return b;
    if (!b.n) return a;
    uint n = a.n + b.n;
    float delta = b.mean - a.mean;
    float weight = float(b.n) / float(n);
    return {n, a.mean + delta * weight,
            a.m2 + b.m2 + delta * delta * (float(a.n) * weight)};
}

inline void group_tree(Moment value, threadgroup Moment *tmp, uint lane, uint width) {
    tmp[lane] = value;
    for (uint stride = width / 2; stride; stride /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) tmp[lane] = combine(tmp[lane], tmp[lane + stride]);
    }
}

#define GROUP_ARGS threadgroup Moment *tmp [[threadgroup(0)]], uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_threadgroup]], uint group [[threadgroup_position_in_grid]], uint i [[thread_position_in_grid]]
#define PRICE_ARGS constant Stream &s [[buffer(0)]], device Moment *out [[buffer(1)]], constant Params &p [[buffer(2)]], constant float &anchor [[buffer(3)]]

inline Moment draw(uint i, constant Params &p, constant Stream &s, float anchor) {
    if (i >= p.n) return {0, 0, 0};
    return {1, payoff(path_normal(i, s), p) - anchor, 0};
}

kernel void price_groups(PRICE_ARGS, GROUP_ARGS) {
    group_tree(draw(i, p, s, anchor), tmp, lane, width);
    if (!lane) out[group] = tmp[0];
}

kernel void price_simd(PRICE_ARGS, GROUP_ARGS, uint simd_width [[threads_per_simdgroup]],
                       uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {
    Moment v = draw(i, p, s, anchor);
    for (uint offset = simd_width / 2; offset; offset /= 2) {
        Moment other = {simd_shuffle_xor(v.n, ushort(offset)),
                        simd_shuffle_xor(v.mean, ushort(offset)),
                        simd_shuffle_xor(v.m2, ushort(offset))};
        v = combine(v, other);
    }
    if (!simd_lane) tmp[simd_id] = v;
    for (uint stride = width / simd_width / 2; stride; stride /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) tmp[lane] = combine(tmp[lane], tmp[lane + stride]);
    }
    if (!lane) out[group] = tmp[0];
}

kernel void merge_groups(device const Moment *in [[buffer(0)]], device Moment *out [[buffer(1)]],
                         constant uint &n [[buffer(2)]], GROUP_ARGS) {
    Moment item = i < n ? in[i] : Moment{0,0,0};
    group_tree(item, tmp, lane, width);
    if (!lane) out[group] = tmp[0];
}

// Two ordered passes over local moments. Coalesce local moments within SIMD groups before each atomic addition.
// CAS on IEEE float bits uses only 32-bit integer atomic support.
inline void atomic_plus(device atomic_uint *dst, float x) {
    uint old = atomic_load_explicit(dst, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(dst, &old, as_type<uint>(as_type<float>(old) + x),
                                                  memory_order_relaxed, memory_order_relaxed)) {}
}
kernel void atomic_total(device const Moment *in [[buffer(0)]], device atomic_uint *out [[buffer(1)]],
                         constant uint &groups [[buffer(2)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float sum = simd_sum(i < groups ? float(in[i].n) * in[i].mean : 0.0f);
    if (!lane) atomic_plus(out, sum);
}
kernel void atomic_deviation(device const Moment *in [[buffer(0)]], device atomic_uint *out [[buffer(1)]],
                             constant uint &groups [[buffer(2)]], constant uint &n [[buffer(3)]],
                             uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float contribution = 0;
    if (i < groups) {
        float mean = as_type<float>(atomic_load_explicit(out, memory_order_relaxed)) / float(n);
        float d = in[i].mean - mean;
        contribution = in[i].m2 + float(in[i].n) * d * d;
    }
    float sum = simd_sum(contribution);
    if (!lane) atomic_plus(out + 1, sum);
}
