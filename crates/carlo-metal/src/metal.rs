use anyhow::{Context, Result, ensure};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{ptr::NonNull, time::Instant};

mod greeks;
mod paths;
mod reduction;
mod risk;
mod rng;

type Object<T> = Retained<ProtocolObject<T>>;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Params {
    n: u32,
    forward: f32,
    strike: f32,
    drift: f32,
    vol: f32,
    sign: f32,
}
const _: () = assert!(size_of::<Params>() == 24 && align_of::<Params>() == 4);

impl From<&carlo_bench::Case> for Params {
    fn from(c: &carlo_bench::Case) -> Self {
        let [forward, strike, drift, vol, sign] = c.constants();
        Self {
            n: c.n,
            forward,
            strike,
            drift,
            vol,
            sign,
        }
    }
}

struct Metal {
    device: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
    library: Object<dyn MTLLibrary>,
}

impl Metal {
    fn new() -> Result<Self> {
        let start = Instant::now();
        let device = MTLCreateSystemDefaultDevice().context("no Metal GPU available")?;
        let queue = device
            .newCommandQueue()
            .context("create Metal command queue")?;
        let init = start.elapsed();
        let start = Instant::now();
        let options = MTLCompileOptions::new();
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let source = NSString::from_str(concat!(
            include_str!("experiments.metal"),
            "\n",
            include_str!("reduction.metal"),
            "\n",
            include_str!("paths.metal"),
            "\n",
            include_str!("greeks.metal"),
            "\n",
            include_str!("risk.metal")
        ));
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|e| anyhow::anyhow!("compile MSL: {e}"))?;
        eprintln!("device_init={init:?} library_compile={:?}", start.elapsed());
        Ok(Self {
            device,
            queue,
            library,
        })
    }

    fn pipeline(&self, name: &str) -> Result<Object<dyn MTLComputePipelineState>> {
        let function = self
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .context("missing kernel")?;
        self.device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| anyhow::anyhow!("{name}: {e}"))
    }

    fn buffer(&self, n: usize) -> Result<Object<dyn MTLBuffer>> {
        let bytes = n.checked_mul(4).context("buffer size overflow")?;
        ensure!(
            bytes > 0 && bytes <= self.device.maxBufferLength(),
            "unsupported buffer length {bytes}"
        );
        self.device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .context("allocate shared Metal buffer")
    }
}

// CPU writes precede commit. Each buffer is dedicated shared storage and the
// caller waits for completion before reusing it. The length check covers the copy.
fn upload<T: Copy>(buf: &ProtocolObject<dyn MTLBuffer>, src: &[T]) {
    assert!(size_of_val(src) <= buf.length());
    unsafe {
        buf.contents()
            .cast::<u8>()
            .as_ptr()
            .copy_from_nonoverlapping(src.as_ptr().cast(), size_of_val(src))
    };
}

struct Dispatch<'a> {
    metal: &'a Metal,
    pipeline: Object<dyn MTLComputePipelineState>,
    buffers: [Object<dyn MTLBuffer>; 3],
    width: usize,
    reduce: bool,
    params: Params,
}

impl Dispatch<'_> {
    fn execute(&self, clock: &mut carlo_bench::StageClock) -> Result<f64> {
        let cmd = self
            .metal
            .queue
            .commandBuffer()
            .context("create command buffer")?;
        let enc = cmd.computeCommandEncoder().context("create encoder")?;
        enc.setComputePipelineState(&self.pipeline);
        // All kernels share slots 0..3. Params is copied synchronously. Group
        // width and output capacity are checked when the dispatch is constructed.
        unsafe {
            for (i, b) in self.buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, i);
            }
            enc.setBytes_length_atIndex(NonNull::from(&self.params).cast(), size_of::<Params>(), 3);
            if self.reduce {
                enc.setThreadgroupMemoryLength_atIndex(self.width * 4, 0);
            }
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            size((self.params.n as usize).div_ceil(self.width)),
            size(self.width),
        );
        enc.endEncoding();
        clock.mark("encoding");
        cmd.commit();
        cmd.waitUntilCompleted();
        ensure!(
            cmd.status() == MTLCommandBufferStatus::Completed,
            "Metal dispatch failed: {:?}",
            cmd.error()
        );
        clock.mark("commit_and_wait");
        Ok((cmd.GPUEndTime() - cmd.GPUStartTime()) * 1e3)
    }
    fn output(&self) -> &[f32] {
        let b = &self.buffers[2];
        // Private method called after a successful synchronous dispatch. The
        // shared allocation is initialized by the kernel for this exact length.
        unsafe { std::slice::from_raw_parts(b.contents().cast::<f32>().as_ptr(), b.length() / 4) }
    }
}

/// Round-trip the same input through private storage; only staging is CPU visible.
fn private_round_trip(m: &Metal, n: usize) -> Result<()> {
    let source = m.buffer(n)?;
    let result = m.buffer(n)?;
    let bytes = source.length();
    let private = m
        .device
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
        .context("allocate private buffer")?;
    let values: Vec<_> = (0..n).map(|i| (i % 127) as f32).collect();
    upload(&source, &values);
    let mut device_time = Vec::new();
    let mut host_time = Vec::new();
    for rep in 0..12 {
        let start = Instant::now();
        let cmd = m.queue.commandBuffer().context("create blit command")?;
        let blit = cmd.blitCommandEncoder().context("create blit encoder")?;
        // Three distinct buffers of equal length. Both copies execute in order.
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &source, 0, &private, 0, bytes,
            );
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &private, 0, &result, 0, bytes,
            );
        }
        blit.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        ensure!(
            cmd.status() == MTLCommandBufferStatus::Completed,
            "private buffer blit failed: {:?}",
            cmd.error()
        );
        if rep > 0 {
            host_time.push(start.elapsed());
            device_time.push(cmd.GPUEndTime() - cmd.GPUStartTime());
        }
        // The synchronous blit initialized exactly n floats in shared storage.
        let copied =
            unsafe { std::slice::from_raw_parts(result.contents().cast::<f32>().as_ptr(), n) };
        ensure!(copied == values, "private round trip mismatch");
    }
    device_time.sort_by(f64::total_cmp);
    host_time.sort();
    println!(
        "private_round_trip_bytes={bytes} gpu_ms={} host_ms={} reps=11",
        device_time[5] * 1000.,
        host_time[5].as_secs_f64() * 1000.
    );
    Ok(())
}

fn chain(mut x: f32) -> f32 {
    for _ in 0..64 {
        x = x.mul_add(0.99, 0.03125);
    }
    x
}

fn experiment(m: &Metal, name: &str, n: usize, width: usize, reps: usize) -> Result<()> {
    let p = Params {
        n: n.try_into()?,
        ..Default::default()
    };
    let pipe = m.pipeline(name)?;
    ensure!(
        width.is_power_of_two() && width <= pipe.maxTotalThreadsPerThreadgroup(),
        "unsupported group width {width}"
    );
    ensure!(n > 0 && reps > 0, "positive size and repetitions required");
    let reduce = name == "group_sum";
    let out = if reduce { n.div_ceil(width) } else { n };
    let d = Dispatch {
        metal: m,
        pipeline: pipe,
        buffers: [m.buffer(n)?, m.buffer(n)?, m.buffer(out)?],
        params: p,
        width,
        reduce,
    };
    let x: Vec<_> = (0..n).map(|i| (i % 127) as f32 / 128.).collect();
    let y: Vec<_> = (0..n).map(|i| (i % 53) as f32 / 64.).collect();
    upload(&d.buffers[0], &x);
    upload(&d.buffers[1], &y);
    match name {
        "add" => compare(&d, name, reps, |i| x[i] + y[i]),
        "saxpy" => compare(&d, name, reps, |i| x[i].mul_add(2.5, y[i])),
        "copy_values" => compare(&d, name, reps, |i| x[i]),
        "compute" => compare(&d, name, reps, |i| chain(x[i])),
        "alternating" => compare(
            &d,
            name,
            reps,
            |i| if i % 2 == 1 { chain(x[i]) } else { x[i] },
        ),
        "contiguous" => compare(
            &d,
            name,
            reps,
            |i| if i >= n / 2 { chain(x[i]) } else { x[i] },
        ),
        "group_sum" => compare(&d, name, reps, |i| {
            x[i * width..n.min((i + 1) * width)].iter().sum()
        }),
        _ => anyhow::bail!("unknown kernel {name}"),
    }
}

fn compare(
    d: &Dispatch<'_>,
    name: &str,
    reps: usize,
    eval: impl Fn(usize) -> f32 + Sync,
) -> Result<()> {
    use rayon::prelude::*;
    let n = d.params.n;
    let width = d.width;
    let out = d.buffers[2].length() / 4;
    let mut reference = vec![0.; out];
    let mut cpu = Vec::new();
    let mut rayon = Vec::new();
    let mut gpu = Vec::new();
    let mut wall = Vec::new();
    let mut clock = carlo_bench::StageClock::from_env();
    for iter in 0..=reps {
        let start = Instant::now();
        reference
            .iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = eval(i));
        std::hint::black_box(&reference);
        let seq = start.elapsed();
        let start = Instant::now();
        reference
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = eval(i));
        let par = start.elapsed();
        let start = Instant::now();
        clock.restart();
        let kernel = d.execute(&mut clock)?;
        let elapsed = start.elapsed();
        ensure!(d.output() == reference, "{name} disagrees with CPU");
        if iter > 0 {
            cpu.push(seq.as_secs_f64() * 1000.);
            rayon.push(par.as_secs_f64() * 1000.);
            gpu.push(kernel);
            wall.push(elapsed.as_secs_f64() * 1000.);
        }
    }
    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(f64::total_cmp);
        (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
    }
    println!(
        "{name},{n},{width},{reps},{:.5},{:.5},{:.5},{:.5}",
        median(&mut cpu),
        median(&mut rayon),
        median(&mut gpu),
        median(&mut wall)
    );
    Ok(())
}

fn shared_gbm<'a>(m: &'a Metal, c: &carlo_bench::Case) -> Result<Dispatch<'a>> {
    let start = Instant::now();
    let pipeline = m.pipeline("gbm")?;
    let compile = start.elapsed();
    ensure!(
        c.width as usize <= pipeline.maxTotalThreadsPerThreadgroup()
            && u64::from(c.n.div_ceil(c.width)) * u64::from(c.width) <= 1u64 << 32,
        "dispatch exceeds pipeline or indexing limit"
    );
    let start = Instant::now();
    let params = Params::from(c);
    let n = c.n as usize;
    let d = Dispatch {
        metal: m,
        pipeline,
        buffers: [m.buffer(n)?, m.buffer(1)?, m.buffer(n)?],
        width: c.width as usize,
        reduce: false,
        params,
    };
    eprintln!("pipeline={compile:?} buffers={:?}", start.elapsed());
    Ok(d)
}

fn price(m: &Metal, c: &carlo_bench::Case) -> Result<()> {
    let d = shared_gbm(m, c)?;
    let mut clock = carlo_bench::StageClock::from_env();
    carlo_bench::measure(c, |z, out| {
        clock.restart();
        upload(&d.buffers[0], z);
        clock.mark("input_copy");
        let time = d.execute(&mut clock)?;
        out.copy_from_slice(d.output());
        clock.mark("output_copy");
        Ok(Some(time))
    })?;
    Ok(())
}

pub fn run() -> Result<()> {
    let m = Metal::new()?;
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("info") => {
            let pipeline = m.pipeline("add")?;
            let device = &m.device;
            println!(
                "metal4={} stage_counters={} dispatch_counters={}",
                device.supportsFamily(MTLGPUFamily::Metal4),
                device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary),
                device.supportsCounterSampling(MTLCounterSamplingPoint::AtDispatchBoundary)
            );
            if let Some(sets) = device.counterSets() {
                for set in sets.iter() {
                    println!("counter_set={}", set.name());
                }
            }
            println!(
                "device={} unified={} simd_width={} pipeline_max_threads={} device_max_threads={:?} threadgroup_bytes={} working_set_bytes={} counter_sets={}",
                device.name(),
                device.hasUnifiedMemory(),
                pipeline.threadExecutionWidth(),
                pipeline.maxTotalThreadsPerThreadgroup(),
                device.maxThreadsPerThreadgroup(),
                device.maxThreadgroupMemoryLength(),
                device.recommendedMaxWorkingSetSize(),
                device.counterSets().map_or(0, |v| v.len())
            );
        }
        Some("risk") => risk::run(&m, &args[1..])?,
        Some("greeks") => greeks::run(&m, &args[1..])?,
        Some("paths") => paths::run(&m, &args[1..])?,
        Some("reduce") => reduction::run(&m, &args[1..])?,
        Some("rng-samples") => rng::samples(&m, &args[1..])?,
        Some("philox-price") => rng::price(&m, &carlo_bench::Case::parse(&args[1..])?)?,
        Some("philox") => rng::benchmark(&m, &carlo_bench::Case::parse(&args[1..])?)?,
        Some("private") => private_round_trip(&m, 1_000_003)?,
        Some("gbm") => {
            let c = carlo_bench::Case::parse(&args[1..])?;
            price(&m, &c)?;
        }
        Some("fundamentals") => {
            ensure!(
                args.len() <= 4,
                "usage: fundamentals [elements width repetitions]"
            );
            let parse = |i: usize, default| -> Result<usize> {
                Ok(args
                    .get(i)
                    .map(|s| s.parse())
                    .transpose()?
                    .unwrap_or(default))
            };
            let (n, w, reps) = (parse(1, 1_000_003)?, parse(2, 128)?, parse(3, 11)?);
            println!("kernel,elements,width,reps,cpu_ms,rayon_ms,gpu_command_ms,host_dispatch_ms");
            for name in [
                "add",
                "saxpy",
                "copy_values",
                "alternating",
                "contiguous",
                "compute",
                "group_sum",
            ] {
                experiment(&m, name, n, w, reps)?;
            }
        }
        _ => anyhow::bail!(
            "expected info, private, gbm, rng-samples, philox, philox-price, paths, greeks, risk, reduce or fundamentals"
        ),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires physical Metal device"]
    fn tails_and_singletons() -> Result<()> {
        let m = Metal::new()?;
        let pipe = m.pipeline("add")?;
        assert!(
            pipe.threadExecutionWidth() > 0
                && pipe.threadExecutionWidth() <= pipe.maxTotalThreadsPerThreadgroup()
        );
        assert!(m.device.maxThreadgroupMemoryLength() >= 32 * 4);
        assert!(m.buffer(0).is_err());
        assert!(m.buffer(usize::MAX).is_err());
        assert_eq!(std::mem::offset_of!(Params, sign), 20);
        private_round_trip(&m, 33)?;
        for n in [1, 31, 32, 33, 257] {
            for name in [
                "add",
                "saxpy",
                "copy_values",
                "alternating",
                "contiguous",
                "compute",
                "group_sum",
            ] {
                experiment(&m, name, n, 32, 1)?;
            }
        }
        for args in [
            "257 32 2 17 call 40000 0.0001 0.1",
            "257 64 2 18 put 100000 0.5 1.2",
        ] {
            let args = args
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            price(&m, &carlo_bench::Case::parse(&args)?)?;
        }
        assert!(experiment(&m, "add", 17, 0, 1).is_err());
        Ok(())
    }
}
