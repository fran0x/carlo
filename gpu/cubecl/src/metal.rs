use anyhow::{Result, ensure};
use carlo_gpu_pricing::{Case, measure};
use cubecl::{
    prelude::*,
    wgpu::{Metal, WgpuDevice, try_init_setup},
};
use std::time::Instant;

#[cube(launch)]
fn gbm(z: &[f32], p: &[f32], out: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < z.len() {
        let terminal = p[0] * f32::exp(p[2] + p[3] * z[i]);
        out[i] = f32::max(p[4] * (terminal - p[1]), 0.);
    }
}

pub fn run(c: &Case) -> Result<()> {
    let start = Instant::now();
    let selector = WgpuDevice::default();
    let setup = try_init_setup::<Metal>(&selector, Default::default())?;
    let info = setup.adapter.get_info();
    use cubecl::wgpu::wgpu::DeviceType;
    ensure!(
        matches!(
            info.device_type,
            DeviceType::IntegratedGpu | DeviceType::DiscreteGpu
        ),
        "expected a hardware device: {info:?}"
    );
    let client = cubecl::Device::Wgpu(selector).client();
    let limits = setup.device.limits();
    let groups = c.n.div_ceil(c.width);
    let rows = groups.div_ceil(limits.max_compute_workgroups_per_dimension);
    let cols = groups.div_ceil(rows);
    let n = c.n as usize;
    ensure!(
        n as u64 * 4 <= limits.max_storage_buffer_binding_size
            && c.width <= limits.max_compute_invocations_per_workgroup
            && c.width <= limits.max_compute_workgroup_size_x
            && rows <= limits.max_compute_workgroups_per_dimension
            && u64::from(rows) * u64::from(cols) * u64::from(c.width) <= 1u64 << 32,
        "size exceeds adapter limits"
    );
    eprintln!(
        "adapter={} backend={:?} init={:?}",
        info.name,
        setup.backend,
        start.elapsed()
    );
    let start = Instant::now();
    let input = client.empty(n * 4);
    let output = client.empty(n * 4);
    let params = client.create_from_slice(bytemuck::cast_slice(&c.constants()));
    eprintln!("buffer_requests={:?}", start.elapsed());
    let mut clock = carlo_gpu_pricing::StageClock::from_env();
    measure(c, |normals, out| {
        clock.restart();
        client.write(
            &input,
            cubecl::bytes::Bytes::from_bytes_vec(bytemuck::cast_slice::<f32, u8>(normals).to_vec()),
        );
        clock.mark("input_write");
        let window = client
            .profile_start()
            .map_err(|e| anyhow::anyhow!("begin profile: {e:?}"))?;
        // Each handle owns exactly the declared count of contiguous f32s.
        // Launch is bounds checked and all handles outlive readback.
        unsafe {
            gbm::launch(
                &client,
                CubeCount::Static(cols, rows, 1),
                CubeDim::new_1d(c.width),
                BufferArg::from_raw_parts(input.clone(), n),
                BufferArg::from_raw_parts(params.clone(), 5),
                BufferArg::from_raw_parts(output.clone(), n),
            );
        }
        clock.mark("profile_start_and_launch");
        let profile = client
            .profile_end(window)
            .map_err(|e| anyhow::anyhow!("end profile: {e:?}"))?;
        let hardware = profile.timing_method() == cubecl::profile::TimingMethod::Device;
        let ticks = pollster::block_on(profile.resolve());
        clock.mark("profile_resolution");
        let result = client
            .read_one(output.clone())
            .map_err(|e| anyhow::anyhow!("read GBM output: {e:?}"))?;
        bytemuck::cast_slice_mut(out).copy_from_slice(&result);
        clock.mark("output_read");
        Ok(ticks
            .filter(|_| hardware)
            .map(|t| t.duration().as_secs_f64() * 1000.))
    })
}

#[test]
#[ignore = "requires Metal GPU"]
fn partial_group() -> Result<()> {
    run(&Case::parse(
        &["257", "32", "2", "17", "put"].map(str::to_owned),
    )?)
}
