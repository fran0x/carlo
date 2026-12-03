use super::{Metal, Object, Params, rng, upload};
use anyhow::{Context, Result, ensure};
use carlo_bench::{Case, StageClock, median, moments};
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::{ptr::NonNull, time::Instant};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Moment {
    n: u32,
    mean: f32,
    m2: f32,
}
const _: () = assert!(size_of::<Moment>() == 12 && align_of::<Moment>() == 4);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Method {
    Local,
    Tree,
    Simd,
    Atomic,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Estimate {
    pub(super) mean: f64,
    var: f64,
}
impl Estimate {
    fn from_m2(n: u32, mean: f64, m2: f64) -> Result<Self> {
        ensure!(
            n > 0 && mean.is_finite() && m2.is_finite() && m2 >= 0.,
            "invalid reduced moments"
        );
        Ok(Self {
            mean,
            var: if n > 1 { m2 / f64::from(n - 1) } else { 0. },
        })
    }
    pub(super) fn se(self, n: u32) -> f64 {
        (self.var / f64::from(n)).sqrt()
    }
}

type Buffer = Object<dyn MTLBuffer>;
type Pipeline = Object<dyn MTLComputePipelineState>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;

pub(super) struct Reduction<'a> {
    m: &'a Metal,
    method: Method,
    width: u32,
    params: Input,
    n: u32,
    work_items: u32,
    stream: [u32; 4],
    anchor: f32,
    first: Pipeline,
    merge: Pipeline,
    atomic: Option<[Pipeline; 2]>,
    partial: [Buffer; 2],
    atomic_result: Buffer,
}

pub(super) fn grid(enc: &Encoder, n: u32, w: u32) {
    let size = |x: u32| MTLSize {
        width: x as usize,
        height: 1,
        depth: 1,
    };
    enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(w)), size(w));
}
// Metal copies the scalar/record immediately. Callers use matching MSL slots and repr(C) layouts.
pub(super) fn constant<T>(enc: &Encoder, slot: usize, p: &T) {
    unsafe { enc.setBytes_length_atIndex(NonNull::from(p).cast(), size_of::<T>(), slot) }
}

enum Input {
    Gbm(Params),
    Heston(super::paths::PathConfig),
}

impl<'a> Reduction<'a> {
    fn new(m: &'a Metal, c: &Case, method: Method) -> Result<Self> {
        let params = Params::from(c);
        let intrinsic = (params.sign * (params.forward - params.strike)).max(0.);
        let anchor = if intrinsic > params.forward * params.vol {
            intrinsic
        } else {
            0.
        };
        Self::build(m, Input::Gbm(params), method, c.width, c.seed, anchor)
    }

    pub(super) fn paths(
        m: &'a Metal,
        p: super::paths::PathConfig,
        width: u32,
        seed: u64,
    ) -> Result<Self> {
        Self::build(m, Input::Heston(p), Method::Tree, width, seed, 0.)
    }

    fn build(
        m: &'a Metal,
        params: Input,
        method: Method,
        w: u32,
        seed: u64,
        anchor: f32,
    ) -> Result<Self> {
        let (n, work_items, name) = match &params {
            Input::Gbm(p) => (
                p.n,
                p.n,
                if method == Method::Simd {
                    "price_simd"
                } else {
                    "price_groups"
                },
            ),
            Input::Heston(p) => (p.n, p.n.div_ceil(p.per_thread), "heston_groups"),
        };
        ensure!(
            w >= 2 && w.is_power_of_two(),
            "group width must be a power of two >= 2"
        );
        let first = m.pipeline(name)?;
        let merge = m.pipeline("merge_groups")?;
        let atomic = if method == Method::Atomic {
            Some([m.pipeline("atomic_total")?, m.pipeline("atomic_deviation")?])
        } else {
            None
        };
        for pipe in [&first, &merge].into_iter().chain(atomic.iter().flatten()) {
            ensure!(
                w as usize <= pipe.maxTotalThreadsPerThreadgroup(),
                "width exceeds pipeline limit"
            );
        }
        let simd = first.threadExecutionWidth();
        ensure!(
            method != Method::Simd || (simd.is_power_of_two() && (w as usize).is_multiple_of(simd)),
            "SIMD method requires whole SIMD groups"
        );
        ensure!(
            (w as usize) * size_of::<Moment>() <= m.device.maxThreadgroupMemoryLength(),
            "threadgroup memory limit exceeded"
        );
        let groups = work_items.div_ceil(w) as usize;
        Ok(Self {
            m,
            method,
            width: w,
            params,
            n,
            work_items,
            anchor,
            stream: rng::stream(seed, 0, 0),
            first,
            merge,
            atomic,
            partial: [
                m.buffer(groups * 3)?,
                m.buffer(groups.div_ceil(w as usize) * 3)?,
            ],
            atomic_result: m.buffer(2)?,
        })
    }

    pub(super) fn execute(&self) -> Result<(Estimate, f64, usize)> {
        let cmd = self
            .m
            .queue
            .commandBuffer()
            .context("create reduction command")?;
        let enc = cmd
            .computeCommandEncoder()
            .context("encode payoff groups")?;
        enc.setComputePipelineState(&self.first);
        constant(&enc, 0, &self.stream);
        match &self.params {
            Input::Gbm(p) => constant(&enc, 2, p),
            Input::Heston(p) => constant(&enc, 2, p),
        }
        constant(&enc, 3, &self.anchor);
        let scratch = self.width as usize * size_of::<Moment>();
        // Each group writes one record. All bound buffers live through command completion.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&self.partial[0]), 0, 1);
            enc.setThreadgroupMemoryLength_atIndex(scratch, 0);
        }
        grid(&enc, self.work_items, self.width);
        enc.endEncoding();
        let mut count = self.work_items.div_ceil(self.width);
        let mut src = 0;
        if let Some(pipelines) = &self.atomic {
            // Previous call has completed. Both accumulators must start at +0.
            upload(&self.atomic_result, &[0u32; 2]);
            for (pass, pipe) in pipelines.iter().enumerate() {
                let enc = cmd
                    .computeCommandEncoder()
                    .context("encode atomic reduction")?;
                enc.setComputePipelineState(pipe);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&self.partial[0]), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&self.atomic_result), 0, 1);
                }
                constant(&enc, 2, &count);
                if pass == 1 {
                    constant(&enc, 3, &self.n);
                }
                grid(&enc, count, self.width);
                enc.endEncoding();
            }
        } else if self.method != Method::Local {
            while count > 1 {
                let enc = cmd.computeCommandEncoder().context("encode moment merge")?;
                enc.setComputePipelineState(&self.merge);
                // Disjoint ping-pong allocations shrink by at least two each pass.
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&self.partial[src]), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&self.partial[1 - src]), 0, 1);
                    enc.setThreadgroupMemoryLength_atIndex(scratch, 0);
                }
                constant(&enc, 2, &count);
                grid(&enc, count, self.width);
                enc.endEncoding();
                src = 1 - src;
                count = count.div_ceil(self.width);
            }
        }
        cmd.commit();
        cmd.waitUntilCompleted();
        ensure!(
            cmd.status() == MTLCommandBufferStatus::Completed,
            "Metal reduction failed: {:?}",
            cmd.error()
        );
        let device_ms = (cmd.GPUEndTime() - cmd.GPUStartTime()) * 1000.;
        let n = self.n;
        if self.atomic.is_some() {
            // Both aligned shared words were initialized before commit and synchronized above.
            let words = unsafe { self.atomic_result.contents().cast::<[f32; 2]>().read() };
            let estimate = Estimate::from_m2(
                n,
                f64::from(self.anchor) + f64::from(words[0]) / f64::from(n),
                words[1].into(),
            )?;
            return Ok((estimate, device_ms, 8));
        }
        let buf = &self.partial[src];
        let bytes = count as usize * size_of::<Moment>();
        ensure!(bytes <= buf.length(), "partial count exceeds allocation");
        // Completed dispatch initialized exactly count aligned records in the shared buffer.
        let parts = unsafe {
            std::slice::from_raw_parts(buf.contents().cast::<Moment>().as_ptr(), count as usize)
        };
        let mut estimate = finish(parts, n)?;
        estimate.mean += f64::from(self.anchor);
        Ok((estimate, device_ms, bytes))
    }
}

fn finish(parts: &[Moment], expected: u32) -> Result<Estimate> {
    let (mut n, mut mean, mut m2) = (0u32, 0., 0.);
    for p in parts {
        ensure!(
            p.n > 0 && p.mean.is_finite() && p.m2.is_finite() && p.m2 >= 0.,
            "invalid partial"
        );
        let next = n.checked_add(p.n).context("count overflow")?;
        let d = f64::from(p.mean) - mean;
        let w = f64::from(p.n) / f64::from(next);
        m2 += f64::from(p.m2) + d * d * (f64::from(n) * w);
        mean += d * w;
        n = next;
    }
    ensure!(n == expected, "lost paths: {n} of {expected}");
    Estimate::from_m2(n, mean, m2)
}

fn row(
    c: &Case,
    name: &str,
    mut execute: impl FnMut() -> Result<(Estimate, f64, usize)>,
    reference: Option<Estimate>,
    deterministic: bool,
) -> Result<Estimate> {
    let mut wall = Vec::new();
    let mut gpu = Vec::new();
    let mut first = None;
    let mut bytes = 0;
    let mut max_price_error = 0f64;
    let mut max_variance_error = 0f64;
    let mut spread = 0f64;
    for rep in 0..=c.reps {
        let start = Instant::now();
        let (e, device, read) = execute()?;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        bytes = read;
        if let Some(r) = reference {
            let price_err = (r.mean - e.mean).abs();
            let var_err = (r.var - e.var).abs();
            max_price_error = max_price_error.max(price_err);
            max_variance_error = max_variance_error.max(var_err);
            let tolerance = if deterministic { 5e-6 } else { 2e-3 };
            ensure!(
                price_err <= tolerance * r.mean.abs().max(1.)
                    && var_err <= 1e-12 + tolerance * r.var.abs(),
                "{name} disagrees with FP64: {e:?} vs {r:?}"
            );
        }
        let base = *first.get_or_insert(e);
        spread = spread.max((e.mean - base.mean).abs());
        if deterministic {
            ensure!(base == e, "fixed-order moments changed");
        }
        if rep == 0 {
            eprintln!("first_total={ms}ms");
        } else {
            wall.push(ms);
            gpu.push(device);
        }
    }
    let total = median(&mut wall);
    let percentile = |p: usize| {
        if c.reps >= 100 {
            wall[(p * wall.len()).div_ceil(100) - 1]
        } else {
            f64::NAN
        }
    };
    let e = first.context("missing result")?;
    let se = e.se(c.n);
    if reference.is_none() && name != "cpu" {
        max_price_error = f64::NAN;
        max_variance_error = f64::NAN;
    }
    println!(
        "{name},{},{},{},{},{:?},{},{},{},{},{:.6},{total:.6},{:.6},{:.6},{bytes},{:.9},{:.9},{se:.9},{:.9},{:.9},{max_price_error:.9},{max_variance_error:.9},{spread:.9}",
        c.n,
        c.width,
        c.reps,
        c.seed,
        c.opt.right,
        c.forward,
        c.opt.k,
        c.opt.t,
        c.sigma,
        median(&mut gpu),
        percentile(95),
        percentile(99),
        e.mean,
        e.var,
        e.mean - 1.96 * se,
        e.mean + 1.96 * se
    );
    Ok(e)
}

pub(super) fn run(m: &Metal, args: &[String]) -> Result<()> {
    let (mode, args) = args
        .split_first()
        .context("expected all, cpu, local, tree, simd or atomic")?;
    let c = Case::parse(args)?;
    ensure!(
        ["all", "cpu", "local", "tree", "simd", "atomic"].contains(&mode.as_str()),
        "unknown reduction {mode}"
    );
    println!(
        "method,paths,width,reps,seed,right,forward,strike,expiry,sigma,device_ms,total_ms,p95_ms,p99_ms,host_bytes,price,sample_variance,se,ci95_low,ci95_high,max_price_error_vs_ref,max_variance_error_vs_ref,max_repeat_price_delta"
    );
    let mut reference = None;
    if mode == "all" || mode == "cpu" {
        let d = rng::dispatch(m, &c, "gbm_philox", 0, 0)?;
        let mut clock = StageClock::from_env();
        reference = Some(row(
            &c,
            "cpu",
            || {
                let time = d.execute(&mut clock)?;
                let (mean, se) = moments(d.output());
                let estimate = Estimate {
                    mean,
                    var: se * se * f64::from(c.n),
                };
                ensure!(
                    mean.is_finite() && estimate.var.is_finite(),
                    "non-finite host estimate"
                );
                Ok((estimate, time, c.n as usize * 4))
            },
            None,
            true,
        )?);
    }
    for (name, method) in [
        ("local", Method::Local),
        ("tree", Method::Tree),
        ("simd", Method::Simd),
        ("atomic", Method::Atomic),
    ] {
        if mode == "all" || mode == name {
            let d = Reduction::new(m, &c, method)?;
            row(
                &c,
                name,
                || d.execute(),
                reference,
                method != Method::Atomic,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merged_moments_and_layout() -> Result<()> {
        assert_eq!(std::mem::offset_of!(Moment, m2), 8);
        let parts = [
            Moment {
                n: 2,
                mean: 3.,
                m2: 2.,
            },
            Moment {
                n: 1,
                mean: 6.,
                m2: 0.,
            },
        ];
        assert_eq!(finish(&parts, 3)?, Estimate { mean: 4., var: 4. });
        assert!(finish(&parts, 4).is_err());
        assert!(
            finish(
                &[Moment {
                    n: 1,
                    mean: 0.,
                    m2: -1.
                }],
                1
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires physical Metal device"]
    fn device_reduction_cases() -> Result<()> {
        let m = Metal::new()?;
        for spec in [
            "all 1 32 2 17 put",
            "all 31 32 2 17 call",
            "all 32 32 2 17 call",
            "all 33 32 2 17 call",
            "all 1025 32 3 19 put",
            "all 32769 32 3 19 call",
            "all 100003 128 3 19 put 100000 0.00000001 0.01",
            "all 257 64 3 42 call 200000 0.00001 0.1",
            "all 100003 512 2 73 call 70000 0.25 1.5",
        ] {
            run(
                &m,
                &spec
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )?;
        }
        for spec in [
            "tree 10 1",
            "tree 10 33",
            "simd 10 2",
            "tree 10 65536",
            "unknown",
        ] {
            assert!(
                run(
                    &m,
                    &spec
                        .split_whitespace()
                        .map(str::to_owned)
                        .collect::<Vec<_>>()
                )
                .is_err()
            );
        }
        Ok(())
    }
}
