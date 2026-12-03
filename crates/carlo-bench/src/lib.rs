//! Shared inputs, timing boundaries and accuracy checks for the terminal GBM experiment.
pub mod philox;

use anyhow::{Context, Result, ensure};
use carlo::{Exec, Right, Sim, Vanilla, black76, gbm};
use std::time::Instant;

pub struct Case {
    pub n: u32,
    pub width: u32,
    pub reps: usize,
    pub seed: u64,
    pub forward: f64,
    pub opt: Vanilla,
    pub sigma: f64,
}

impl Case {
    /// Positional CLI arguments keep the three executables interchangeable.
    pub fn parse(args: &[String]) -> Result<Self> {
        ensure!(
            args.len() <= 9,
            "usage: [paths width reps seed call|put strike expiry sigma forward]"
        );
        fn get<T: std::str::FromStr>(a: &[String], i: usize, default: T) -> Result<T> {
            match a.get(i) {
                None => Ok(default),
                Some(s) => s
                    .parse()
                    .ok()
                    .with_context(|| format!("invalid argument {}: {s}", i + 1)),
            }
        }
        let c = Self {
            n: get(args, 0, 1_000_000)?,
            width: get(args, 1, 128)?,
            reps: get(args, 2, 11)?,
            seed: get(args, 3, 42)?,
            opt: Vanilla {
                right: match args.get(4).map(String::as_str).unwrap_or("call") {
                    "call" => Right::Call,
                    "put" => Right::Put,
                    _ => anyhow::bail!("right must be call or put"),
                },
                k: get(args, 5, 72_000.)?,
                t: get(args, 6, 0.21)?,
            },
            sigma: get(args, 7, 0.3833)?,
            forward: get(args, 8, 67_931.42)?,
        };
        ensure!(
            c.n > 0 && c.width > 0 && c.reps > 0,
            "positive paths, width and repetitions required"
        );
        black76::price(c.forward, &c.opt, c.sigma)?;
        ensure!(
            c.sigma > 0. && c.opt.t > 0.,
            "positive volatility and expiry required"
        );
        let p = c.constants();
        ensure!(
            p.iter().all(|v| v.is_finite()) && p[0] > 0. && p[1] > 0. && p[3] > 0.,
            "parameters outside FP32 range"
        );
        Ok(c)
    }
    pub fn constants(&self) -> [f32; 5] {
        [
            self.forward as f32,
            self.opt.k as f32,
            (-0.5 * self.sigma * self.sigma * self.opt.t) as f32,
            (self.sigma * self.opt.t.sqrt()) as f32,
            if self.opt.right == Right::Call {
                1.
            } else {
                -1.
            },
        ]
    }
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}
/// Median of a nonempty timing sample. Sorts the observations in place.
pub fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
}
/// FP64 sample moments used by the shared-input and GPU-native experiments.
pub fn moments(xs: &[f32]) -> (f64, f64) {
    let (mut mean, mut m2) = (0., 0.);
    for (i, &x) in xs.iter().enumerate() {
        let d = f64::from(x) - mean;
        mean += d / (i + 1) as f64;
        m2 += d * (f64::from(x) - mean);
    }
    let se = if xs.len() > 1 {
        (m2 / (xs.len() - 1) as f64 / xs.len() as f64).sqrt()
    } else {
        0.
    };
    (mean, se)
}

/// The callback uploads the normals, dispatches, waits and fills all payoffs.
/// Optional device time is milliseconds, independently of the host timer.
pub fn measure(
    case: &Case,
    mut dispatch: impl FnMut(&[f32], &mut [f32]) -> Result<Option<f64>>,
) -> Result<()> {
    let n = case.n as usize;
    let mut normals = vec![0.; n];
    let mut input = vec![0.; n];
    let mut out = vec![0.; n];
    let [f, k, d, v, sign] = case.constants();
    let mut times: [Vec<f64>; 8] = Default::default();
    let exact = black76::price(case.forward, &case.opt, case.sigma)?;
    let mut first = None;
    let mut result = (0., 0., 0., 0., 0.);
    let mut cold = 0.;
    for rep in 0..=case.reps {
        let mut cpu = [0.; 2];
        let mut baseline = None;
        for (i, exec) in [Exec::Sequential, Exec::Parallel].into_iter().enumerate() {
            let start = Instant::now();
            let e = gbm::european(
                case.forward,
                &case.opt,
                case.sigma,
                &Sim {
                    paths: case.n.into(),
                    seed: case.seed,
                    exec,
                },
            )?;
            cpu[i] = ms(start);
            if let Some(b) = baseline {
                ensure!(e == b, "CPU execution disagreement");
            }
            baseline = Some(e);
        }
        let start = Instant::now();
        carlo::gbm_normals(&mut normals, case.seed);
        let rng = ms(start);
        let cast_start = Instant::now();
        for (z, &z64) in input.iter_mut().zip(&normals) {
            *z = z64 as f32;
        }
        let cast = ms(cast_start);
        let host_start = Instant::now();
        let device = dispatch(&input, &mut out)?;
        let host = ms(host_start);
        let reduce_start = Instant::now();
        let (price, se) = moments(&out);
        let reduction = ms(reduce_start);
        let total = ms(start);
        if rep == 0 {
            cold = total;
            let mut reference_mean = 0.;
            let mut max32 = 0f64;
            let mut max64 = 0f64;
            let drift = -0.5 * case.sigma * case.sigma * case.opt.t;
            let vol = case.sigma * case.opt.t.sqrt();
            for (i, ((&z, &z32), &y)) in normals.iter().zip(&input).zip(&out).enumerate() {
                let terminal = case.forward * (drift + vol * z).exp();
                let ref64 = case.opt.payoff(terminal);
                reference_mean += (ref64 - reference_mean) / (i + 1) as f64;
                let ref32 = ((f * (d + v * z32).exp() - k) * sign).max(0.);
                let scale = terminal.max(case.opt.k);
                let err = (f64::from(y) - ref64).abs();
                ensure!(
                    y.is_finite()
                        && y >= 0.
                        && ref32.is_finite()
                        && terminal.is_finite()
                        && err <= 2e-6 * scale,
                    "path payoff exceeds FP32 tolerance: {y} vs {ref64}"
                );
                max32 = max32.max(f64::from((y - ref32).abs()));
                max64 = max64.max(err);
            }
            let reference = baseline.context("missing CPU estimate")?;
            ensure!(
                (reference_mean - reference.price).abs()
                    <= 1e-10 * case.forward.max(reference.price),
                "shared FP64 paths disagree with Carlo"
            );
            result = (price, se, price - reference.price, max32, max64);
            first = Some((price, se));
        } else {
            ensure!(
                first == Some((price, se)),
                "estimate changed across identical runs"
            );
            for (bucket, t) in times.iter_mut().zip([
                cpu[0],
                cpu[1],
                rng,
                cast,
                host,
                reduction,
                total,
                device.unwrap_or(f64::NAN),
            ]) {
                bucket.push(t);
            }
        }
    }
    let [seq, par, rng, cast, host, reduce, total, gpu] = times.each_mut().map(|x| median(x));
    let (price, se, bias, max32, max64) = result;
    eprintln!(
        "million_paths_per_s={:.3} seq_speedup={:.3} rayon_speedup={:.3} ci95=[{:.6},{:.6}]",
        n as f64 / total / 1000.,
        seq / total,
        par / total,
        price - 1.96 * se,
        price + 1.96 * se
    );
    for quantile in [95, 99] {
        if case.reps >= 100 {
            let rank = (quantile * case.reps).div_ceil(100) - 1;
            eprintln!("total_p{quantile}_ms={:.6}", times[6][rank]);
        }
    }
    println!(
        "paths,width,reps,seed,right,seq_ms,rayon_ms,rng_ms,cast_ms,host_dispatch_ms,reduce_ms,total_ms,device_ms,first_total_ms,price,se,black76,paired_bias,max_path_fp32,max_path_fp64"
    );
    println!(
        "{n},{},{},{},{:?},{seq:.6},{par:.6},{rng:.6},{cast:.6},{host:.6},{reduce:.6},{total:.6},{gpu:.6},{cold:.6},{price:.9},{se:.9},{exact:.9},{bias:.9},{max32:.9},{max64:.9}",
        case.width, case.reps, case.seed, case.opt.right
    );
    Ok(())
}

/// Optional host-side breakdown for diagnostic runs, written to stderr.
/// Use separate invocations with tracing disabled for published total latency.
pub struct StageClock(Option<Instant>);

impl StageClock {
    pub fn from_env() -> Self {
        Self(std::env::var_os("CARLO_STAGE_TIMES").map(|_| Instant::now()))
    }
    pub fn mark(&mut self, stage: &str) {
        if let Some(start) = &mut self.0 {
            eprintln!("{stage}_us={:.3}", start.elapsed().as_secs_f64() * 1e6);
            *start = Instant::now();
        }
    }
    pub fn restart(&mut self) {
        if self.0.is_some() {
            self.0 = Some(Instant::now());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sample_moments_and_invalid_parameters() {
        assert_eq!(moments(&[3.]), (3., 0.));
        assert_eq!(moments(&[1., 3.]), (2., 1.));
        for input in [
            "0",
            "10 0",
            "10 32 0",
            "10 32 2 42 invalid",
            "10 32 2 42 call NaN",
            "10 32 2 42 call 72000 0.21 1e100",
        ] {
            let args = input
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            assert!(Case::parse(&args).is_err());
        }
    }
}
