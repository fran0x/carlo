use super::{Metal, Object, reduction::constant, upload};
use anyhow::{Context, Result, ensure};
use carlo::{
    Exec,
    var::{
        self, Instrument, Position, Shocks, VarConfig, VarReport,
        experiment::{Inputs, KnockOut},
    },
};
use carlo_gpu_pricing::median;
use objc2_metal::*;
use std::time::Instant;

const F: f64 = 67931.42;
const DAY: f64 = 1. / 365.;
const SHOCKS: Shocks = Shocks {
    spot_vol: 0.45,
    vol_of_vol: 1.,
    rho: -0.4,
};

struct Case {
    cfg: VarConfig,
    book: Vec<Position>,
    copies: usize,
    reps: usize,
    batch: usize,
    width: u32,
}

fn arg<T: std::str::FromStr>(a: &[String], i: usize, d: T) -> Result<T> {
    match a.get(i) {
        Some(v) => v
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid argument {}: {v}", i + 1)),
        None => Ok(d),
    }
}
impl Case {
    fn parse(a: &[String]) -> Result<Self> {
        ensure!(
            a.len() <= 8,
            "usage: risk [scenarios inner_paths book_blocks reps seed batch_rows width confidence]"
        );
        let scenarios: u32 = arg(a, 0, 2000)?;
        let inner: u32 = arg(a, 1, 500)?;
        let copies = arg(a, 2, 1usize)?;
        let reps = arg(a, 3, 5usize)?;
        let seed = arg(a, 4, 1u64)?;
        let batch: usize = arg(a, 5, 256)?;
        let width = arg(a, 6, 128u32)?;
        let confidence = arg(a, 7, 0.99)?;
        ensure!(
            scenarios > 0
                && inner > 0
                && (1..=32).contains(&copies)
                && reps > 0
                && batch > 0
                && width.is_power_of_two()
                && confidence > 0.
                && confidence < 1.,
            "positive scenario/path/batch/repetition counts, 1..32 blocks, power-of-two width and 0 < confidence < 1 required"
        );
        let book = (0..copies)
            .flat_map(|i| var::sample_book(F * (1. + i as f64 * 0.005)))
            .collect();
        Ok(Self {
            cfg: VarConfig {
                scenarios: scenarios.into(),
                nested_paths: inner.into(),
                seed,
                confidence,
                exec: Exec::Sequential,
            },
            book,
            copies,
            reps,
            batch: batch.min(scenarios as usize + 1),
            width,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Quote {
    forward: f32,
    strike: f32,
    drift: f32,
    vol: f32,
    log_barrier: f32,
    steps: u32,
    knocked_out: u32,
}
impl From<KnockOut> for Quote {
    fn from(q: KnockOut) -> Self {
        Self {
            forward: q.forward as f32,
            strike: q.strike as f32,
            drift: (-0.5 * q.iv * q.iv * DAY) as f32,
            vol: (q.iv * DAY.sqrt()) as f32,
            log_barrier: (q.barrier / q.forward).ln() as f32,
            steps: q.steps as u32,
            knocked_out: (q.forward >= q.barrier).into(),
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Partial {
    sum: f32,
    ambiguous: u32,
}
const _: () = assert!(size_of::<Quote>() == 28 && size_of::<Partial>() == 8);

struct Runtime<'a> {
    m: &'a Metal,
    pipe: Object<dyn MTLComputePipelineState>,
    cum: Object<dyn MTLBuffer>,
    quotes: Object<dyn MTLBuffer>,
    out: Object<dyn MTLBuffer>,
    groups: u32,
    width: u32,
    inner: u32,
}
impl<'a> Runtime<'a> {
    fn new(m: &'a Metal, c: &Case, split: bool, days: usize) -> Result<Self> {
        let inner = c.cfg.nested_paths as u32;
        let groups = if split { inner.div_ceil(c.width) } else { 1 };
        let pipe = m.pipeline("nested_risk")?;
        ensure!(
            c.width as usize <= pipe.maxTotalThreadsPerThreadgroup()
                && c.width as usize * 8 <= m.device.maxThreadgroupMemoryLength(),
            "threadgroup exceeds Metal limits"
        );
        let jobs = (c.batch + 6) * c.copies;
        ensure!(
            jobs * (groups as usize) <= u32::MAX as usize
                && days * (inner as usize) <= u32::MAX as usize
                && groups.checked_mul(c.width).is_some(),
            "risk grid exceeds u32 indexing"
        );
        Ok(Self {
            m,
            pipe,
            cum: m.buffer((days * inner as usize).max(1))?,
            quotes: m.buffer(jobs * 7)?,
            out: m.buffer(jobs * groups as usize * 2)?,
            groups,
            width: c.width,
            inner,
        })
    }
    fn dispatch(&self, jobs: &[Quote]) -> Result<(Vec<(f64, u32)>, f64)> {
        upload(&self.quotes, jobs);
        let cmd = self.m.queue.commandBuffer().context("risk command")?;
        let enc = cmd.computeCommandEncoder().context("risk encoder")?;
        enc.setComputePipelineState(&self.pipe);
        constant(&enc, 2, &[self.inner, self.groups]);
        // Allocations cover the live rows and all path groups. Wait before host access or reuse.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&self.cum), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&self.quotes), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&self.out), 0, 3);
            enc.setThreadgroupMemoryLength_atIndex(self.width as usize * 8, 0);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: self.groups as usize,
                height: jobs.len(),
                depth: 1,
            },
            MTLSize {
                width: self.width as usize,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        ensure!(
            cmd.status() == MTLCommandBufferStatus::Completed,
            "risk dispatch failed: {:?}",
            cmd.error()
        );
        let count = jobs.len() * self.groups as usize;
        ensure!(count <= self.out.length() / 8, "partial buffer too short");
        // All count aligned records were initialized by the synchronous dispatch.
        let partials = unsafe {
            std::slice::from_raw_parts(self.out.contents().cast::<Partial>().as_ptr(), count)
        };
        let prices = partials
            .chunks_exact(self.groups as usize)
            .map(|p| {
                let sum = p.iter().map(|x| f64::from(x.sum)).sum::<f64>();
                let ambiguous = p.iter().map(|x| x.ambiguous).sum();
                (sum / f64::from(self.inner), ambiguous)
            })
            .collect();
        Ok((prices, 1000. * (cmd.GPUEndTime() - cmd.GPUStartTime())))
    }
}

struct Sample {
    report: VarReport,
    pnl: Vec<f64>,
    device: f64,
    prepare: f64,
    tail: f64,
    ambiguous: u64,
    max_quote_error: f64,
    replays: usize,
}
fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

fn execute(c: &Case, rt: &Runtime<'_>, guarded: bool, validate: bool) -> Result<Sample> {
    let start = Instant::now();
    let inputs = Inputs::new(&c.book, F, &SHOCKS, &c.cfg)?;
    let (cum, days) = inputs.cumulative();
    let n = rt.inner as usize;
    // Each GPU SIMD group reads adjacent path values for a fixed day.
    let mut packed = vec![0f32; cum.len()];
    for (path, src) in cum.chunks_exact(days).enumerate() {
        for (day, &z) in src.iter().enumerate() {
            packed[day * n + path] = z as f32;
        }
    }
    upload(&rt.cum, &packed);
    let prepare = elapsed(start);
    let mut replays = 0;
    let mut device = 0.;
    let mut ambiguous = 0u64;
    let mut max_quote_error = 0f64;
    let rows = c.cfg.scenarios as usize + 1;
    let mut values = Vec::with_capacity(rows);
    for first in (0..rows).step_by(c.batch) {
        let end = (first + c.batch).min(rows);
        let mut jobs = Vec::new();
        // Ask the CPU pricer for its nested calls in order, including all seven
        // quadrature nodes. Replay the same pricing logic below with their answers.
        for row in first..end {
            inputs.value(row, |q| {
                jobs.push(q);
                0.
            })?;
        }
        let encoded = jobs.iter().copied().map(Quote::from).collect::<Vec<_>>();
        let (mut prices, ms) = rt.dispatch(&encoded)?;
        device += ms;
        for (&q, (price, near)) in jobs.iter().zip(&mut prices) {
            let near = *near;
            if guarded && near > 0 {
                *price = inputs.nested_price(q)?;
                replays += 1;
            }
            let price = *price;
            ensure!(price.is_finite() && price >= 0., "invalid nested price");
            ambiguous += u64::from(near);
            if validate {
                let error = (inputs.nested_price(q)? - price).abs();
                // One ambiguous barrier classification can change a whole payoff.
                let roundoff = (2e-6
                    + f64::from(rt.inner.div_ceil(rt.groups * rt.width)) * f64::from(f32::EPSILON))
                    * q.forward.max(q.barrier);
                let bound = roundoff + f64::from(near) * (q.barrier - q.strike).max(0.) / n as f64;
                ensure!(
                    error <= bound,
                    "paired nested error {error} exceeds {bound}"
                );
                max_quote_error = max_quote_error.max(error);
            }
        }
        let mut prices = prices.into_iter();
        for row in first..end {
            values.push(inputs.value(row, |_| prices.next().map_or(f64::NAN, |p| p.0))?);
        }
        ensure!(prices.next().is_none(), "unused nested quotes");
    }
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "invalid book revaluation"
    );
    let base = values[0];
    let pnl = values[1..].iter().map(|v| v - base).collect::<Vec<_>>();
    let start = Instant::now();
    let report = inputs.report(base, &mut pnl.clone())?;
    Ok(Sample {
        report,
        pnl,
        device,
        prepare,
        tail: elapsed(start),
        ambiguous,
        replays,
        max_quote_error,
    })
}

fn worst(pnl: &[f64], n: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..pnl.len()).collect();
    ids.sort_by(|&a, &b| pnl[a].total_cmp(&pnl[b]).then(a.cmp(&b)));
    ids.truncate(n);
    ids.sort_unstable();
    ids
}

pub(super) fn run(m: &Metal, args: &[String]) -> Result<()> {
    use carlo::var::experiment::{monitoring_days, tail_size};
    use rayon::prelude::*;
    let c = Case::parse(args)?;
    let days = monitoring_days(&c.book);
    let pool_bytes = u128::from(c.cfg.nested_paths) * days as u128 * 16;
    let rows_bytes = u128::from(c.cfg.scenarios) * 80;
    ensure!(
        c.width as usize <= m.pipeline("nested_risk")?.maxTotalThreadsPerThreadgroup(),
        "width exceeds pipeline limit"
    );
    let max_groups = c.cfg.nested_paths.div_ceil(u64::from(c.width));
    let jobs = (c.batch as u128 + 6) * c.copies as u128;
    let device_rows = jobs * (28 + 8 * u128::from(max_groups));
    ensure!(
        pool_bytes + rows_bytes + device_rows
            <= u128::from(m.device.recommendedMaxWorkingSetSize()),
        "risk batch exceeds the recommended working set"
    );
    let mut cpu = None;
    let mut cpu_ms = [0.; 2];
    for (timing, exec) in cpu_ms.iter_mut().zip([Exec::Sequential, Exec::Parallel]) {
        let mut times = Vec::new();
        for rep in 0..=c.reps {
            let start = Instant::now();
            let report = var::one_day(&c.book, F, &SHOCKS, &VarConfig { exec, ..c.cfg })?;
            let ms = elapsed(start);
            ensure!(cpu.is_none_or(|r| r == report), "CPU modes differ");
            cpu = Some(report);
            if rep > 0 {
                times.push(ms);
            }
        }
        *timing = median(&mut times);
    }
    let inputs = Inputs::new(&c.book, F, &SHOCKS, &c.cfg)?;
    let base = inputs.reference(0)?;
    let pnl = (1..=c.cfg.scenarios as usize)
        .into_par_iter()
        .map(|row| inputs.reference(row).map(|p| p - base))
        .collect::<Result<Vec<_>, _>>()?;
    let reference = inputs.report(base, &mut pnl.clone())?;
    drop(inputs);
    ensure!(
        cpu == Some(reference),
        "FP64 replay differs from production risk engine"
    );
    let tail_n = tail_size(&c.cfg);
    let tail = worst(&pnl, tail_n);
    println!(
        "layout,scenarios,inner_paths,positions,days,reps,seed,batch_rows,width,confidence,tail_count,seq_ms,rayon_ms,device_ms,prepare_ms,tail_ms,total_ms,base,var,es,cpu_base,cpu_var,cpu_es,max_quote_abs_error,max_pnl_abs_error,tail_members_changed,ambiguous_path_valuations,fp64_quote_replays,device_buffer_bytes"
    );
    for (split, guarded, name) in [
        (false, false, "one-group"),
        (true, false, "split-inner"),
        (true, true, "split-guarded"),
    ] {
        let rt = Runtime::new(m, &c, split, days)?;
        let first = execute(&c, &rt, guarded, true)?;
        let mut times: [Vec<f64>; 4] = Default::default();
        for _ in 0..c.reps {
            let start = Instant::now();
            let s = execute(&c, &rt, guarded, false)?;
            let wall = elapsed(start);
            for (bucket, value) in times.iter_mut().zip([s.device, s.prepare, s.tail, wall]) {
                bucket.push(value);
            }
            ensure!(
                s.report == first.report
                    && s.pnl == first.pnl
                    && s.ambiguous == first.ambiguous
                    && s.replays == first.replays,
                "risk result changed on repeat"
            );
        }
        let [device, prepare, sort, wall] = times.each_mut().map(|t| median(t));
        let max_pnl = first
            .pnl
            .iter()
            .zip(&pnl)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        let changed = worst(&first.pnl, tail_n)
            .iter()
            .filter(|id| tail.binary_search(id).is_err())
            .count();
        let r = first.report;
        let nested_qty: f64 = c
            .book
            .iter()
            .filter(|p| matches!(p.instrument, Instrument::UpAndOutCall { .. }))
            .map(|p| p.qty.abs())
            .sum();
        let value_bound = nested_qty * first.max_quote_error + 1e-8;
        ensure!(
            (r.base_value - base).abs() <= value_bound && max_pnl <= 2. * value_bound,
            "portfolio error exceeds quantity-weighted nested errors"
        );
        // Both tail statistics are 1-Lipschitz in the maximum scenario error.
        for delta in [
            r.var - reference.var,
            r.expected_shortfall - reference.expected_shortfall,
        ] {
            ensure!(
                delta.abs() <= max_pnl + 1e-8,
                "tail aggregation disagrees with paired scenario bound"
            );
        }
        println!(
            "{name},{},{},{},{days},{},{},{},{},{},{tail_n},{},{},{device},{prepare},{sort},{wall},{},{},{},{},{},{},{},{max_pnl},{changed},{},{},{}",
            c.cfg.scenarios,
            c.cfg.nested_paths,
            c.book.len(),
            c.reps,
            c.cfg.seed,
            c.batch,
            c.width,
            c.cfg.confidence,
            cpu_ms[0],
            cpu_ms[1],
            r.base_value,
            r.var,
            r.expected_shortfall,
            reference.base_value,
            reference.var,
            reference.expected_shortfall,
            first.max_quote_error,
            first.ambiguous,
            first.replays,
            rt.cum.length() + rt.quotes.length() + rt.out.length()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }
    #[test]
    fn rejects_invalid_sizes_and_confidence() {
        for a in [
            "0",
            "3 0",
            "3 4 0",
            "3 4 1 0",
            "3 4 1 1 1 0",
            "3 4 1 1 1 1 3",
            "3 4 1 1 1 1 32 1",
        ] {
            assert!(Case::parse(&args(a)).is_err());
        }
        assert_eq!(size_of::<Quote>(), 28);
        assert_eq!(worst(&[3., -4., -4., 1.], 1), vec![1]);
    }
    #[test]
    #[ignore = "requires physical Metal device"]
    fn device_risk_tail_and_batch_edges() -> Result<()> {
        let m = Metal::new()?;
        // An exact hit at the monitored log barrier knocks out even an ITM
        // payoff. Near-threshold diagnostics count both inner paths.
        let small = Case::parse(&args("2 2 1 1 42 2 32"))?;
        let rt = Runtime::new(&m, &small, true, 1)?;
        upload(&rt.cum, &[1f32, 1.]);
        let at = Quote {
            forward: 100.,
            strike: 90.,
            drift: 0.,
            vol: 0.1,
            log_barrier: 0.1,
            steps: 1,
            knocked_out: 0,
        };
        let (prices, _) = rt.dispatch(&[
            at,
            Quote { steps: 0, ..at },
            Quote {
                knocked_out: 1,
                ..at
            },
        ])?;
        assert_eq!(prices, vec![(0., 2), (10., 0), (0., 0)]);
        // Place the barrier at an actual FP64 path maximum in tomorrow's
        // valuation; exercise the entire flagged-quote replay and book assembly.
        let mut edge = Case::parse(&args("1 17 1 1 42 1 32"))?;
        let pool = Inputs::new(&edge.book, F, &SHOCKS, &edge.cfg)?;
        let mut quote = None;
        pool.value(1, |q| {
            quote = Some(q);
            0.
        })?;
        let q = quote.context("fixture needs a knock-out")?;
        let (cum, days) = pool.cumulative();
        let peak = cum
            .chunks_exact(days)
            .map(|path| {
                path.iter()
                    .enumerate()
                    .map(|(i, z)| -0.5 * q.iv * q.iv * DAY * (i + 1) as f64 + q.iv * DAY.sqrt() * z)
                    .fold(0., f64::max)
            })
            .find(|x| *x > 0.)
            .context("fixture needs positive path maximum")?;
        drop(pool);
        for p in &mut edge.book {
            if let Instrument::UpAndOutCall { barrier, .. } = &mut p.instrument {
                *barrier = q.forward * peak.exp();
            }
        }
        let rt = Runtime::new(&m, &edge, true, days)?;
        let sample = execute(&edge, &rt, true, true)?;
        let pool = Inputs::new(&edge.book, F, &SHOCKS, &edge.cfg)?;
        assert!(sample.replays > 0);
        assert!((sample.pnl[0] - (pool.reference(1)? - pool.reference(0)?)).abs() < 0.1);
        for spec in [
            "1 1 1 1 42 1 32",
            "33 129 2 2 41 7 32 0.9",
            "17 513 1 1 18446744073709551615 1 64 0.6",
        ] {
            run(&m, &args(spec))?;
        }
        Ok(())
    }
}
