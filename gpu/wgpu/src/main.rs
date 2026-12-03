use anyhow::{Result, ensure};
use carlo_gpu_pricing::{Case, measure};
use std::time::Instant;
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

mod shader_log;

fn main() -> Result<()> {
    if std::env::var_os("CARLO_SHADER_LOG").is_some() {
        shader_log::enable()?;
    }
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.first().is_some_and(|x| x == "gbm"), "expected gbm");
    run(&Case::parse(&args[1..])?)
}

fn run(c: &Case) -> Result<()> {
    let start = Instant::now();
    let adapter = pollster::block_on(w::Instance::default().request_adapter(&Default::default()))?;
    let info = adapter.get_info();
    ensure!(
        matches!(
            info.device_type,
            w::DeviceType::IntegratedGpu | w::DeviceType::DiscreteGpu
        ),
        "expected a physical GPU, found {info:?}"
    );
    let features = adapter.features() & w::Features::TIMESTAMP_QUERY;
    let (device, queue) = pollster::block_on(adapter.request_device(&w::DeviceDescriptor {
        required_features: features,
        required_limits: adapter.limits(),
        ..Default::default()
    }))?;
    eprintln!(
        "adapter={} backend={:?} init={:?}",
        info.name,
        info.backend,
        start.elapsed()
    );
    let limits = device.limits();
    let bytes = u64::from(c.n) * 4;
    ensure!(
        bytes <= limits.max_storage_buffer_binding_size
            && c.width <= limits.max_compute_workgroup_size_x
            && c.width <= limits.max_compute_invocations_per_workgroup,
        "size exceeds adapter limit"
    );
    let groups = c.n.div_ceil(c.width);
    let rows = groups.div_ceil(limits.max_compute_workgroups_per_dimension);
    let cols = groups.div_ceil(rows);
    ensure!(
        rows <= limits.max_compute_workgroups_per_dimension
            && u64::from(rows) * u64::from(cols) * u64::from(c.width) <= 1u64 << 32,
        "dispatch exceeds indexing limits"
    );
    let start = Instant::now();
    let module = device.create_shader_module(w::ShaderModuleDescriptor {
        label: Some("terminal GBM"),
        source: w::ShaderSource::Wgsl(include_str!("gbm.wgsl").into()),
    });
    let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("gbm"),
        cache: None,
        compilation_options: w::PipelineCompilationOptions {
            constants: &[("width", c.width.into())],
            ..Default::default()
        },
    });
    eprintln!("pipeline={:?}", start.elapsed());
    let start = Instant::now();
    let buffer = |size, usage| {
        device.create_buffer(&w::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let input = buffer(bytes, U::STORAGE | U::COPY_DST);
    let output = buffer(bytes, U::STORAGE | U::COPY_SRC);
    let params = device.create_buffer_init(&w::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&c.constants()),
        usage: U::STORAGE,
    });
    let entries = [&input, &output, &params]
        .into_iter()
        .enumerate()
        .map(|(i, b)| w::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    let bind = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let offset = bytes.next_multiple_of(8);
    let timestamps = features.contains(w::Features::TIMESTAMP_QUERY).then(|| {
        (
            device.create_query_set(&w::QuerySetDescriptor {
                label: None,
                ty: w::QueryType::Timestamp,
                count: 2,
            }),
            buffer(16, U::QUERY_RESOLVE | U::COPY_SRC),
        )
    });
    let staging = buffer(offset + 16, U::MAP_READ | U::COPY_DST);
    eprintln!(
        "buffers={:?} timestamps={}",
        start.elapsed(),
        timestamps.is_some()
    );
    let mut clock = carlo_gpu_pricing::StageClock::from_env();
    measure(c, |normals, out| {
        clock.restart();
        queue.write_buffer(&input, 0, bytemuck::cast_slice(normals));
        clock.mark("input_write");
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&w::ComputePassDescriptor {
                label: None,
                timestamp_writes: timestamps
                    .as_ref()
                    .map(|(q, _)| w::ComputePassTimestampWrites {
                        query_set: q,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }),
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(cols, rows, 1);
        }
        enc.copy_buffer_to_buffer(&output, 0, &staging, 0, bytes);
        if let Some((q, resolve)) = &timestamps {
            enc.resolve_query_set(q, 0..2, resolve, 0);
            enc.copy_buffer_to_buffer(resolve, 0, &staging, offset, 16);
        }
        clock.mark("encoding");
        queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(w::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(w::PollType::wait_indefinitely())?;
        rx.recv()??;
        clock.mark("submit_and_map_wait");
        let view = staging.slice(..).get_mapped_range()?;
        bytemuck::cast_slice_mut(out).copy_from_slice(&view[..bytes as usize]);
        let time = timestamps.as_ref().map(|_| {
            let ticks: &[u64] = bytemuck::cast_slice(&view[offset as usize..]);
            ticks[1].saturating_sub(ticks[0]) as f64 * f64::from(queue.get_timestamp_period()) / 1e6
        });
        drop(view);
        staging.unmap();
        clock.mark("output_read");
        Ok(time)
    })
}

#[test]
#[ignore = "requires a physical GPU"]
fn partial_group() -> Result<()> {
    run(&Case::parse(
        &["257", "32", "2", "17", "put"].map(str::to_owned),
    )?)
}
