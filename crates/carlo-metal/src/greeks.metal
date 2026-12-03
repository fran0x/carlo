// Grid = path groups x contract tiles x scenarios. Each output belongs to
// exactly one group. FP64 host code sums these partials in path-group order.
struct BatchShape { uint paths, contracts, groups, tile; float spot_bump; };
struct Scenario { float forward, drift, vol; };
kernel void batch_greeks(constant Stream &stream [[buffer(0)]],
                         constant BatchShape &b [[buffer(1)]],
                         device const Scenario *scenarios [[buffer(2)]],
                         device const float2 *contracts [[buffer(3)]],
                         device float *partials [[buffer(4)]],
                         threadgroup float4 *scratch [[threadgroup(0)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]],
                         uint3 group_size [[threads_per_threadgroup]]) {
    uint width = group_size.x;
    uint path = group.x * width + lane;
    uint first = group.y * b.tile;
    uint scenario = group.z;
    float4 values = 0;
    if (path < b.paths) {
        // Four consecutive strikes share one expiry. Scenario 5 uses base dynamics.
        Scenario s = scenarios[(first / 4) * 5 + (scenario == 5 ? 0 : scenario)];
        float z = path_normal(path, stream);
        float terminal = s.forward * exp(s.drift + s.vol * z);
        for (uint j = 0; j < b.tile && first + j < b.contracts; ++j) {
            float2 contract = contracts[first + j]; // strike, call/put sign
            float intrinsic = terminal - contract.x;
            // For either right the symmetric second payoff difference is a tent
            // around the strike with half-width terminal * relative forward bump.
            values[j] = scenario == 5 ? max(terminal * b.spot_bump - abs(intrinsic), 0.0f)
                                      : max(contract.y * intrinsic, 0.0f);
        }
    }
    scratch[lane] = values;
    for (uint stride = width / 2; stride; stride /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) scratch[lane] += scratch[lane + stride];
    }
    if (!lane) {
        for (uint j = 0; j < b.tile && first + j < b.contracts; ++j)
            partials[((first + j) * 6 + scenario) * b.groups + group.x] = scratch[0][j];
    }
}
