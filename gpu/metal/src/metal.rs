use anyhow::{Context, Result, ensure};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{ptr::NonNull, time::Instant};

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
        let source = NSString::from_str(include_str!("experiments.metal"));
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
fn upload(buf: &ProtocolObject<dyn MTLBuffer>, src: &[f32]) {
    assert!(size_of_val(src) <= buf.length());
    unsafe {
        buf.contents()
            .cast::<f32>()
            .as_ptr()
            .copy_from_nonoverlapping(src.as_ptr(), src.len())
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
    fn execute(&self) -> Result<f64> {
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
        cmd.commit();
        cmd.waitUntilCompleted();
        ensure!(
            cmd.status() == MTLCommandBufferStatus::Completed,
            "Metal dispatch failed: {:?}",
            cmd.error()
        );
        Ok((cmd.GPUEndTime() - cmd.GPUStartTime()) * 1e3)
    }
    fn output(&self) -> &[f32] {
        let b = &self.buffers[2];
        // Private method called after a successful synchronous dispatch. The
        // shared allocation is initialized by the kernel for this exact length.
        unsafe { std::slice::from_raw_parts(b.contents().cast::<f32>().as_ptr(), b.length() / 4) }
    }
}

fn chain(mut x: f32) -> f32 {
    for _ in 0..64 {
        x = x.mul_add(0.99, 0.03125);
    }
    x
}

fn experiment(m: &Metal, name: &str, n: usize, width: usize, reps: usize) -> Result<()> {
    use rayon::prelude::*;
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
    let eval = |i: usize| match name {
        "add" => x[i] + y[i],
        "saxpy" => x[i].mul_add(2.5, y[i]),
        "compute" => chain(x[i]),
        "alternating" if i % 2 == 1 => chain(x[i]),
        "contiguous" if i >= n / 2 => chain(x[i]),
        "group_sum" => x[i * width..n.min((i + 1) * width)].iter().sum(),
        _ => x[i],
    };
    let mut reference = vec![0.; out];
    let mut cpu = Vec::new();
    let mut rayon = Vec::new();
    let mut gpu = Vec::new();
    let mut wall = Vec::new();
    for iter in 0..reps + 1 {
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
        let kernel = d.execute()?;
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

fn price(m: &Metal, c: &carlo_gpu_pricing::Case) -> Result<()> {
    let start = Instant::now();
    let pipeline = m.pipeline("gbm")?;
    let compile = start.elapsed();
    ensure!(
        c.width as usize <= pipeline.maxTotalThreadsPerThreadgroup(),
        "group width exceeds pipeline limit"
    );
    let start = Instant::now();
    let [forward, strike, drift, vol, sign] = c.constants();
    let params = Params {
        n: c.n,
        forward,
        strike,
        drift,
        vol,
        sign,
    };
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
    carlo_gpu_pricing::measure(c, |z, out| {
        upload(&d.buffers[0], z);
        let time = d.execute()?;
        out.copy_from_slice(d.output());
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
        Some("gbm") => {
            let c = carlo_gpu_pricing::Case::parse(&args[1..])?;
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
        _ => anyhow::bail!("expected info, gbm or fundamentals"),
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
            price(&m, &carlo_gpu_pricing::Case::parse(&args)?)?;
        }
        assert!(experiment(&m, "add", 17, 0, 1).is_err());
        Ok(())
    }
}
