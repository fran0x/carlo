override width: u32;
@group(0) @binding(0) var<storage, read> normals: array<f32>;
@group(0) @binding(1) var<storage, read_write> payoffs: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<f32,5>;

@compute @workgroup_size(width)
fn gbm(@builtin(global_invocation_id) id: vec3<u32>,
       @builtin(num_workgroups) groups: vec3<u32>) {
    let i = id.x + id.y * groups.x * width;
    if i < arrayLength(&normals) {
        let terminal = p[0] * exp(p[2] + p[3] * normals[i]);
        payoffs[i] = max(p[4] * (terminal - p[1]), 0.0);
    }
}
