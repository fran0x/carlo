// Grid rows are nested valuations, columns are cooperating inner-path groups.
struct RiskQuote {
    float forward, strike, drift, vol, log_barrier;
    uint steps, knocked_out;
};
struct RiskShape { uint paths, groups; };
struct RiskPartial { float sum; uint ambiguous; };

kernel void nested_risk(device const float *cum [[buffer(0)]],
                        device const RiskQuote *quotes [[buffer(1)]],
                        constant RiskShape &shape [[buffer(2)]],
                        device RiskPartial *out [[buffer(3)]],
                        threadgroup RiskPartial *scratch [[threadgroup(0)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]],
                        uint3 size [[threads_per_threadgroup]]) {
    RiskQuote q = quotes[group.y];
    RiskPartial acc = {0, 0};
    uint stride = shape.groups * size.x;
    for (uint path = group.x * size.x + lane; !q.knocked_out && path < shape.paths;) {
        float y = 0;
        bool alive = true, ambiguous = false;
        for (uint day = 0; day < q.steps; ++day) {
            float drift = float(day + 1) * q.drift;
            float shock = q.vol * cum[day * shape.paths + path];
            y = drift + shock;
            // Count decisions close enough to the FP32 rounding scale that the
            // FP64 replay could classify the path differently.
            float scale = abs(drift) + abs(shock) + abs(q.log_barrier) + 1e-8f;
            ambiguous |= abs(y - q.log_barrier) <= 8e-7f * scale;
            if (y >= q.log_barrier) { alive = false; break; }
        }
        if (alive) acc.sum += max(q.forward * exp(y) - q.strike, 0.0f);
        acc.ambiguous += uint(ambiguous);
        if (shape.paths - path <= stride) break;
        path += stride;
    }
    scratch[lane] = acc;
    for (uint offset = size.x / 2; offset; offset /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < offset) {
            scratch[lane].sum += scratch[lane + offset].sum;
            scratch[lane].ambiguous += scratch[lane + offset].ambiguous;
        }
    }
    if (!lane) out[group.y * shape.groups + group.x] = scratch[0];
}
