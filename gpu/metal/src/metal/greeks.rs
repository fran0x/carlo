use super::{Metal, Object, reduction::constant, rng, upload};
use anyhow::{Context, Result, ensure};
use carlo::{
    Exec, Right, Sim, Vanilla, black76, gbm,
    greeks::{SPOT_BUMP, VOL_BUMP},
};
use carlo_gpu_pricing::{Case, StageClock, median};
use objc2_metal::*;
use rayon::prelude::*;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct Shape {
    paths: u32,
    contracts: u32,
    groups: u32,
    tile: u32,
    spot_bump: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Scenario {
    forward: f32,
    drift: f32,
    vol: f32,
}
const _: () = assert!(size_of::<Shape>() == 20 && size_of::<Scenario>() == 12);

struct Book {
    case: Case,
    contracts: Vec<Vanilla>,
    spot: f64,
    vol: f64,
}

fn arg<T: std::str::FromStr>(args: &[String], index: usize, default: T) -> Result<T> {
    match args.get(index) {
        Some(a) => a
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid argument {}: {a}", index + 1)),
        None => Ok(default),
    }
}

impl Book {
    fn parse(args: &[String]) -> Result<Self> {
        ensure!(
            args.len() <= 7,
            "usage: greeks [paths contracts reps seed relative_spot_bump absolute_vol_bump width]"
        );
        let mut case = Case::parse(&[])?;
        case.n = arg(args, 0, 100003)?;
        let count = arg(args, 1, 8usize)?;
        case.reps = arg(args, 2, 7)?;
        case.seed = arg(args, 3, 42)?;
        case.width = arg(args, 6, 128)?;
        let spot = arg(args, 4, SPOT_BUMP)?;
        let vol = arg(args, 5, VOL_BUMP)?;
        ensure!(
            case.n > 0
                && case.reps > 0
                && (1..=32).contains(&count)
                && case.width.is_power_of_two(),
            "positive paths/reps, 1..32 contracts and power-of-two width required"
        );
        ensure!(
            spot > 0. && spot < 1. && vol > 0. && vol < case.sigma,
            "invalid central difference bumps"
        );
        for (base, bump) in [(case.forward, case.forward * spot), (case.sigma, vol)] {
            ensure!(
                ((base - bump) as f32) < base as f32 && ((base + bump) as f32) > base as f32,
                "bump collapses at FP32 precision"
            );
        }
        let contracts = (0..count)
            .map(|i| Vanilla {
                k: [60000., 68000., 72000., 80000.][i % 4],
                t: 0.21 * (i / 4 + 1) as f64,
                right: if i % 2 == 0 { Right::Call } else { Right::Put },
            })
            .collect();
        Ok(Self {
            case,
            contracts,
            spot,
            vol,
        })
    }
    fn bumps(&self) -> [(f64, f64); 5] {
        let (f, s) = (self.case.forward, self.case.sigma);
        let h = f * self.spot;
        [
            (f, s),
            (f + h, s),
            (f - h, s),
            (f, s + self.vol),
            (f, s - self.vol),
        ]
    }
    fn metrics(&self, prices: [f64; 5]) -> [f64; 4] {
        let [base, up, down, vol_up, vol_down] = prices;
        let h = self.case.forward * self.spot;
        [
            base,
            (up - down) / (2. * h),
            ((up - base) + (down - base)) / (h * h),
            (vol_up - vol_down) * 0.01 / (2. * self.vol),
        ]
    }
    fn cpu(&self, exec: Exec) -> Result<Vec<[f64; 4]>> {
        let sim = Sim {
            paths: self.case.n.into(),
            seed: self.case.seed,
            exec,
        };
        self.contracts
            .iter()
            .map(|opt| {
                let mut prices = [0.; 5];
                for (p, (f, s)) in prices.iter_mut().zip(self.bumps()) {
                    *p = gbm::european(f, opt, s, &sim)?.price;
                }
                Ok(self.metrics(prices))
            })
            .collect()
    }
}

// Reuse one CPU Philox draw across the entire book, including every bump.
fn batch_cpu(
    b: &Book,
    blocks: &mut [Vec<[f64; 6]>],
    dynamics: &[[(f64, f64, f64); 5]],
) -> Vec<[f64; 5]> {
    const BLOCK: u32 = 1024;
    blocks.par_iter_mut().enumerate().for_each(|(id, partial)| {
        partial.fill([0.; 6]);
        let start = id as u32 * BLOCK;
        for path in start..start.saturating_add(BLOCK).min(b.case.n) {
            let z = f64::from(rng::normal(path, b.case.seed, 0, 0));
            for (bucket, options) in b.contracts.chunks(4).enumerate() {
                let terminals = dynamics[bucket].map(|(f, d, v)| f * (d + v * z).exp());
                for (j, o) in options.iter().enumerate() {
                    let sums = &mut partial[bucket * 4 + j];
                    for (sum, terminal) in sums.iter_mut().zip(terminals) {
                        *sum += o.payoff(terminal);
                    }
                    sums[5] += (terminals[0] * b.spot - (terminals[0] - o.k).abs()).max(0.);
                }
            }
        }
    });
    (0..b.contracts.len())
        .map(|i| {
            let mut sums = [0.; 6];
            for block in blocks.iter() {
                for (sum, x) in sums.iter_mut().zip(block[i]) {
                    *sum += x;
                }
            }
            let [base, up, down, vu, vd, tent] = sums.map(|x| x / f64::from(b.case.n));
            let [p, d, g, v] = b.metrics([base, up, down, vu, vd]);
            [p, d, g, v, tent / (b.spot * b.case.forward).powi(2)]
        })
        .collect()
}

// One command encodes all paths, contracts and revaluations. Both GPU layouts
// return exactly the same group records and use the same host FP64 finish.
struct Batch<'a> {
    m: &'a Metal,
    pipe: Object<dyn MTLComputePipelineState>,
    params: Object<dyn MTLBuffer>,
    strikes: Object<dyn MTLBuffer>,
    partial: Object<dyn MTLBuffer>,
    s: Shape,
    width: u32,
    seed: u64,
}

impl<'a> Batch<'a> {
    fn new(m: &'a Metal, b: &Book, tile: u32) -> Result<Self> {
        let c = &b.case;
        let pipe = m.pipeline("batch_greeks")?;
        ensure!(
            c.width as usize <= pipe.maxTotalThreadsPerThreadgroup()
                && c.width as usize * 16 <= m.device.maxThreadgroupMemoryLength(),
            "threadgroup exceeds pipeline limits"
        );
        let s = Shape {
            paths: c.n,
            contracts: b.contracts.len() as u32,
            groups: c.n.div_ceil(c.width),
            tile,
            spot_bump: b.spot as f32,
        };
        let words = s
            .contracts
            .checked_mul(6)
            .and_then(|v| v.checked_mul(s.groups))
            .context("partial index exceeds u32")?;
        let scenarios: Vec<_> = b
            .contracts
            .chunks(4)
            .flat_map(|bucket| {
                let t = bucket[0].t;
                b.bumps().map(|(f, sigma)| Scenario {
                    forward: f as f32,
                    drift: (-0.5 * sigma * sigma * t) as f32,
                    vol: (sigma * t.sqrt()) as f32,
                })
            })
            .collect();
        let pairs: Vec<_> = b
            .contracts
            .iter()
            .map(|o| [o.k as f32, if o.right == Right::Call { 1. } else { -1. }])
            .collect();
        let params = m.buffer(3 * scenarios.len())?;
        let strikes = m.buffer(2 * pairs.len())?;
        upload(&params, &scenarios);
        upload(&strikes, &pairs);
        Ok(Self {
            m,
            pipe,
            params,
            strikes,
            partial: m.buffer(words as usize)?,
            s,
            width: c.width,
            seed: c.seed,
        })
    }

    fn execute(&self, b: &Book) -> Result<(Vec<[f64; 5]>, f64)> {
        let cmd = self.m.queue.commandBuffer().context("batch command")?;
        let enc = cmd.computeCommandEncoder().context("batch encoder")?;
        enc.setComputePipelineState(&self.pipe);
        constant(&enc, 0, &rng::stream(self.seed, 0, 0));
        constant(&enc, 1, &self.s);
        // All bindings live through completion. Each group writes one word per
        // live strike at a distinct validated (contract, scenario, group) index.
        unsafe {
            for (i, buf) in [&self.params, &self.strikes, &self.partial]
                .into_iter()
                .enumerate()
            {
                enc.setBuffer_offset_atIndex(Some(buf), 0, i + 2);
            }
            enc.setThreadgroupMemoryLength_atIndex(self.width as usize * 16, 0);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: self.s.groups as usize,
                height: self.s.contracts.div_ceil(self.s.tile) as usize,
                depth: 6,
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
            "batch failed: {:?}",
            cmd.error()
        );
        // Shared allocation contains only group sums; every word was initialized.
        let words = unsafe {
            std::slice::from_raw_parts(
                self.partial.contents().cast::<f32>().as_ptr(),
                self.partial.length() / 4,
            )
        };
        let groups = self.s.groups as usize;
        let mut estimates = Vec::with_capacity(b.contracts.len());
        for contract in words.chunks_exact(groups * 6) {
            let mut sums = [0.; 6];
            for (sum, partial) in sums.iter_mut().zip(contract.chunks_exact(groups)) {
                *sum =
                    partial.iter().copied().map(f64::from).sum::<f64>() / f64::from(self.s.paths);
            }
            let [base, up, down, vu, vd, tent] = sums;
            let [p, d, g, v] = b.metrics([base, up, down, vu, vd]);
            let metrics = [p, d, g, v, tent / (b.case.forward * b.spot).powi(2)];
            ensure!(
                metrics.iter().all(|v| v.is_finite()),
                "nonfinite batch result"
            );
            estimates.push(metrics);
        }
        Ok((estimates, 1000. * (cmd.GPUEndTime() - cmd.GPUStartTime())))
    }
}

#[derive(Default, Clone)]
struct Reference {
    mean: [f64; 4],
    m2: [f64; 4],
    gamma_tolerance: f64,
}

fn replay(m: &Metal, b: &Book) -> Result<Vec<Reference>> {
    // Extract the exact device normals outside the timed region. The dimension is
    // fixed across maturities too; these are marginal prices, not joint paths.
    let normals = rng::dispatch(m, &b.case, "normals_philox", 0, 0)?;
    normals.execute(&mut StageClock::from_env())?;
    let mut refs = vec![Reference::default(); b.contracts.len()];
    let h = b.case.forward * b.spot;
    for (bucket, options) in b.contracts.chunks(4).enumerate() {
        let t = options[0].t;
        let dynamics = b.bumps().map(|(f, s)| (f, -0.5 * s * s * t, s * t.sqrt()));
        for (i, &z) in normals.output().iter().enumerate() {
            let terminals = dynamics.map(|(f, d, v)| f * (d + v * f64::from(z)).exp());
            for (j, o) in options.iter().enumerate() {
                let r = &mut refs[bucket * 4 + j];
                let metrics = b.metrics(terminals.map(|x| o.payoff(x)));
                for ((mean, m2), v) in r.mean.iter_mut().zip(&mut r.m2).zip(metrics) {
                    let diff = v - *mean;
                    *mean += diff / (i + 1) as f64;
                    *m2 += diff * (v - *mean);
                }
                // Outside the tent support even an FP32-scale terminal perturbation
                // leaves gamma exactly zero. Inside, the tent is Lipschitz.
                let dx = 2e-6 * terminals[0].max(o.k);
                if (terminals[0] - o.k).abs() <= terminals[0] * b.spot + dx * (1. + b.spot) {
                    r.gamma_tolerance += dx * (1. + b.spot) / (h * h * f64::from(b.case.n));
                }
            }
        }
    }
    Ok(refs)
}

fn check(b: &Book, o: &Vanilla, v: [f64; 5], r: &Reference) -> Result<()> {
    let price_tol = 2e-6 * b.case.forward.max(o.k);
    let h = b.case.forward * b.spot;
    let tolerances = [
        price_tol,
        price_tol / h,
        4. * price_tol / (h * h),
        price_tol * 0.01 / b.vol,
        r.gamma_tolerance + 2e-6 * r.mean[2].abs() + 1e-12,
    ];
    for ((value, expected), tol) in v
        .into_iter()
        .zip([r.mean[0], r.mean[1], r.mean[2], r.mean[3], r.mean[2]])
        .zip(tolerances)
    {
        ensure!(
            (value - expected).abs() <= tol,
            "strike {}: {value} differs from shared-shock {expected} by more than {tol}",
            o.k
        );
    }
    Ok(())
}

pub(super) fn run(m: &Metal, args: &[String]) -> Result<()> {
    let b = Book::parse(args)?;
    let references = replay(m, &b)?;
    let dynamics: Vec<_> = b
        .contracts
        .chunks(4)
        .map(|opts| {
            let t = opts[0].t;
            b.bumps().map(|(f, s)| (f, -0.5 * s * s * t, s * t.sqrt()))
        })
        .collect();
    let mut blocks = vec![vec![[0.; 6]; b.contracts.len()]; b.case.n.div_ceil(1024) as usize];
    let mut batch_times = Vec::new();
    let cpu_batch = batch_cpu(&b, &mut blocks, &dynamics);
    for _ in 0..b.case.reps {
        let start = Instant::now();
        let estimates = batch_cpu(&b, &mut blocks, &dynamics);
        batch_times.push(start.elapsed().as_secs_f64() * 1000.);
        ensure!(estimates == cpu_batch, "batched CPU not repeatable");
    }
    for ((o, &v), r) in b.contracts.iter().zip(&cpu_batch).zip(&references) {
        check(&b, o, v, r)?;
    }
    let cpu_batch_ms = median(&mut batch_times);
    let mut cpu_ms = [0.; 2];
    let mut cpu = None;
    for (timing, exec) in cpu_ms.iter_mut().zip([Exec::Sequential, Exec::Parallel]) {
        let mut times = Vec::new();
        for rep in 0..=b.case.reps {
            let start = Instant::now();
            let current = b.cpu(exec)?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            ensure!(
                cpu.as_ref().is_none_or(|x| *x == current),
                "CPU modes or repetitions disagree"
            );
            cpu = Some(current);
            if rep > 0 {
                times.push(ms);
            }
        }
        *timing = median(&mut times);
    }
    let cpu = cpu.context("missing CPU control")?;
    println!(
        "tile,paths,contracts,reps,seed,spot_bump,vol_bump,width,device_ms,wall_ms,seq_ms,rayon_ms,partial_bytes,instrument,strike,expiry,right,price,delta,gamma,vega,gamma_tent,replay_price,replay_delta,replay_gamma,replay_vega,se_price,se_delta,se_gamma,se_vega,analytic_price,analytic_delta,analytic_gamma,analytic_vega,analytic_fd_delta,analytic_fd_gamma,analytic_fd_vega,cpu_price,cpu_delta,cpu_gamma,cpu_vega,cpu_batch_ms"
    );
    let mut baseline = None;
    for tile in [1, 4] {
        let batch = Batch::new(m, &b, tile)?;
        let (first, _) = batch.execute(&b)?;
        ensure!(
            baseline.as_ref().is_none_or(|x| *x == first),
            "layouts disagree"
        );
        let mut wall = Vec::new();
        let mut device = Vec::new();
        for _ in 0..b.case.reps {
            let start = Instant::now();
            let (current, ms) = batch.execute(&b)?;
            wall.push(start.elapsed().as_secs_f64() * 1000.);
            device.push(ms);
            ensure!(current == first, "batch not repeatable");
        }
        let (device, wall) = (median(&mut device), median(&mut wall));
        for (i, ((o, &v), r)) in b.contracts.iter().zip(&first).zip(&references).enumerate() {
            check(&b, o, v, r)?;
            let exact = black76::greeks(b.case.forward, o, b.case.sigma)?;
            let mut prices = [0.; 5];
            for (p, (f, s)) in prices.iter_mut().zip(b.bumps()) {
                *p = black76::price(f, o, s)?;
            }
            let fd = b.metrics(prices);
            let mut row = vec![format!(
                "{tile},{},{},{},{},{},{},{},{device},{wall},{},{},{},{i},{},{},{:?}",
                b.case.n,
                b.contracts.len(),
                b.case.reps,
                b.case.seed,
                b.spot,
                b.vol,
                b.case.width,
                cpu_ms[0],
                cpu_ms[1],
                batch.partial.length(),
                o.k,
                o.t,
                o.right
            )];
            let n = f64::from(b.case.n);
            let se = r.m2.map(|x| {
                if n > 1. {
                    (x / ((n - 1.) * n)).sqrt()
                } else {
                    f64::NAN
                }
            });
            row.extend(
                v.into_iter()
                    .chain(r.mean)
                    .chain(se)
                    .chain([
                        prices[0],
                        exact.delta,
                        exact.gamma,
                        exact.vega,
                        fd[1],
                        fd[2],
                        fd[3],
                    ])
                    .chain(cpu[i])
                    .chain([cpu_batch_ms])
                    .map(|x| x.to_string()),
            );
            println!("{}", row.join(","));
        }
        baseline = Some(first);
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
    fn configuration_and_conventions() -> Result<()> {
        for spec in [
            "0",
            "10 0",
            "10 33",
            "10 2 0",
            "10 1 1 42 1e-10",
            "10 1 1 42 0.01 0.5",
            "10 1 1 42 0.01 0.01 3",
        ] {
            assert!(Book::parse(&args(spec)).is_err());
        }
        let b = Book::parse(&[])?;
        let o = &b.contracts[0];
        let reference = carlo::greeks::bump_and_reprice(
            |f, s| black76::price(f, o, s),
            b.case.forward,
            b.case.sigma,
        )?;
        let values = b.bumps().map(|(f, s)| black76::price(f, o, s).unwrap());
        let [_, delta, gamma, vega] = b.metrics(values);
        assert_eq!(delta, reference.delta);
        assert!((gamma - reference.gamma).abs() < 1e-14);
        assert!((vega - reference.vega).abs() < 1e-12);
        Ok(())
    }
    #[test]
    #[ignore = "requires physical Metal device"]
    fn device_batch_and_precision() -> Result<()> {
        let m = Metal::new()?;
        for spec in [
            "1 1 1 42",
            "129 7 2 18446744073709551615 0.01 0.01 32",
            "8193 5 1 43 0.00001 0.0001 64",
        ] {
            run(&m, &args(spec))?;
        }
        Ok(())
    }
}
