use super::{
    Metal,
    reduction::{Reduction, constant, grid},
    rng,
};
use anyhow::{Context, Result, bail, ensure};
use carlo::{
    Exec, Right, Sim,
    paths::{self, Heston, HestonReplay, Model, Payoff, Scheme},
};
use carlo_gpu_pricing::{median, moments};
use objc2_metal::*;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PathConfig {
    pub(super) n: u32,
    steps: u32,
    pub(super) per_thread: u32,
    qe: u32,
    kind: u32,
    early: u32,
    forward: f32,
    strike: f32,
    barrier: f32,
    dt: f32,
    v0: f32,
    kappa: f32,
    theta: f32,
    xi: f32,
    rho: f32,
    rho_c: f32,
    coeff: [f32; 8],
    immigration: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Sample {
    payoff: f32,
    hit: u32,
    steps: u32,
}
const _: () = assert!(
    size_of::<PathConfig>() == 100
        && std::mem::offset_of!(PathConfig, coeff) == 64
        && size_of::<Sample>() == 12
);

struct Validation {
    paths: u32,
    flips: u32,
    max_error: f64,
    bias: f64,
    mean_steps: f64,
}

fn validate(
    m: &Metal,
    p: PathConfig,
    seed: u64,
    width: u32,
    replay: &HestonReplay,
    barrier: f64,
) -> Result<Validation> {
    // Bound the diagnostic allocation and keep MSL's path*steps index in range.
    let p = PathConfig {
        n: p.n.min(2048).min(1_048_576 / p.steps),
        ..p
    };
    ensure!(
        p.n > 0,
        "shared-shock diagnostic supports at most 1,048,576 steps"
    );
    let pipe = m.pipeline("heston_probe")?;
    ensure!(
        width as usize <= pipe.maxTotalThreadsPerThreadgroup(),
        "probe width exceeds hardware limit"
    );
    let n = p.n as usize;
    let count = n * p.steps as usize;
    let out = m.buffer(3 * n)?;
    let shocks = m.buffer(2 * count)?;
    let cmd = m.queue.commandBuffer().context("probe command")?;
    let enc = cmd.computeCommandEncoder().context("probe encoder")?;
    enc.setComputePipelineState(&pipe);
    constant(&enc, 0, &rng::stream(seed, 0, 0));
    constant(&enc, 2, &p);
    // Each path initializes one record and steps pairs in disjoint shared buffers.
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&out), 0, 1);
        enc.setBuffer_offset_atIndex(Some(&shocks), 0, 3);
    }
    grid(&enc, p.n, width);
    enc.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();
    ensure!(
        cmd.status() == MTLCommandBufferStatus::Completed,
        "path probe failed: {:?}",
        cmd.error()
    );
    // Completed writes, aligned shared storage and lengths match the allocation above.
    let samples =
        unsafe { std::slice::from_raw_parts(out.contents().cast::<Sample>().as_ptr(), n) };
    let pairs =
        unsafe { std::slice::from_raw_parts(shocks.contents().cast::<[f32; 2]>().as_ptr(), count) };
    let mut result = Validation {
        paths: p.n,
        flips: 0,
        max_error: 0.,
        bias: 0.,
        mean_steps: 0.,
    };
    let mut values = Vec::with_capacity(n);
    for (sample, z) in samples.iter().zip(pairs.chunks_exact(p.steps as usize)) {
        let (reference, peak) = replay.replay(z)?;
        let delta = f64::from(sample.payoff) - reference;
        ensure!(
            delta.is_finite() && sample.hit <= 1 && sample.steps <= p.steps,
            "invalid probe output"
        );
        let tolerance = 2e-4 * peak.max(f64::from(p.strike));
        if p.kind == 3 && (sample.hit == 1) != (peak >= barrier) {
            ensure!(
                (peak - barrier).abs() <= tolerance,
                "barrier mismatch away from threshold"
            );
            result.flips += 1;
        } else {
            ensure!(
                delta.abs() <= tolerance,
                "shared-shock payoff error {delta} exceeds {tolerance}"
            );
            result.max_error = result.max_error.max(delta.abs());
        }
        result.bias += delta / n as f64;
        result.mean_steps += f64::from(sample.steps) / n as f64;
        values.push(sample.payoff);
    }
    let (price, se) = moments(&values);
    let (estimate, ..) = Reduction::paths(m, p, width, seed)?.execute()?;
    for (actual, expected) in [(estimate.mean, price), (estimate.se(p.n), se)] {
        ensure!(
            (actual - expected).abs() <= 1e-5 * expected.abs().max(1.),
            "production reduction {actual} differs from probe {expected}"
        );
    }
    Ok(result)
}

fn arg<T: std::str::FromStr>(args: &[String], index: usize, default: T) -> Result<T> {
    match args.get(index) {
        Some(s) => s
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid argument {}: {s}", index + 1)),
        None => Ok(default),
    }
}

pub(super) fn run(m: &Metal, args: &[String]) -> Result<()> {
    experiment(m, args).map(|_| ())
}

fn experiment(m: &Metal, args: &[String]) -> Result<super::reduction::Estimate> {
    ensure!(
        args.len() <= 17,
        "expected scheme payoff [paths steps reps seed width paths_per_thread forward strike expiry barrier v0 kappa theta xi rho]"
    );
    let scheme = match args.first().map(String::as_str).unwrap_or("euler") {
        "euler" => Scheme::Euler,
        "qe" => Scheme::Qe,
        _ => bail!("expected euler or qe"),
    };
    let name = args.get(1).map(String::as_str).unwrap_or("asian");
    let n = arg(args, 2, 100003u32)?;
    let steps = arg(args, 3, 76u32)?;
    let reps = arg(args, 4, 5u32)?;
    let seed = arg(args, 5, 42u64)?;
    let width = arg(args, 6, 128u32)?;
    let per_thread = arg(args, 7, 1u32)?;
    ensure!(
        n > 0 && steps > 0 && reps > 0 && (1..=8).contains(&per_thread),
        "positive paths, steps, reps and 1..8 paths per thread required"
    );
    let f = arg(args, 8, 67931.42)?;
    let k = arg(args, 9, 72000.)?;
    let t = arg(args, 10, 0.21)?;
    let barrier = arg(args, 11, 90000.)?;
    let h = Heston {
        v0: arg(args, 12, 0.16)?,
        kappa: arg(args, 13, 2.)?,
        theta: arg(args, 14, 0.2)?,
        xi: arg(args, 15, 1.2)?,
        rho: arg(args, 16, -0.3)?,
    };
    let (payoff, kind) = match name {
        "call" => (
            Payoff::European {
                k,
                right: Right::Call,
            },
            0,
        ),
        "put" => (
            Payoff::European {
                k,
                right: Right::Put,
            },
            1,
        ),
        "asian" => (Payoff::AsianCall { k }, 2),
        "barrier" | "barrier-early" => (Payoff::UpAndOutCall { k, barrier }, 3),
        _ => bail!("expected call, put, asian, barrier or barrier-early"),
    };
    let replay = HestonReplay::new(h, scheme, f, t, steps, payoff)?;
    let dt = t / f64::from(steps);
    let coeff = replay
        .qe_coefficients()
        .unwrap_or_default()
        .map(|x| x as f32);
    let p = PathConfig {
        n,
        steps,
        per_thread,
        qe: u32::from(scheme == Scheme::Qe),
        kind,
        early: u32::from(name == "barrier-early"),
        forward: f as f32,
        strike: k as f32,
        barrier: barrier as f32,
        dt: dt as f32,
        v0: h.v0 as f32,
        kappa: h.kappa as f32,
        theta: h.theta as f32,
        xi: h.xi as f32,
        rho: h.rho as f32,
        rho_c: (1. - h.rho * h.rho).sqrt() as f32,
        coeff,
        immigration: (-h.theta * (-h.kappa * dt).exp_m1()) as f32,
    };
    ensure!(
        [
            p.forward,
            p.strike,
            p.barrier,
            p.dt,
            p.v0,
            p.kappa,
            p.theta,
            p.xi,
            p.immigration
        ]
        .into_iter()
        .chain(coeff)
        .all(f32::is_finite)
            && p.forward > 0.
            && p.strike > 0.
            && p.dt > 0.,
        "inputs exceed FP32 range"
    );
    ensure!(
        kind != 3 || (p.barrier > p.strike && (f >= barrier) == (p.forward >= p.barrier)),
        "FP32 rounding changes barrier ordering at inception"
    );
    let reducer = Reduction::paths(m, p, width, seed)?;
    let v = validate(m, p, seed, width, &replay, barrier)?;
    let mut host = Vec::new();
    let mut device = Vec::new();
    let (first, ..) = reducer.execute()?;
    for _ in 0..reps {
        let start = Instant::now();
        let (e, ms, _) = reducer.execute()?;
        host.push(start.elapsed().as_secs_f64() * 1000.);
        ensure!(e == first, "non-repeatable GPU moments");
        device.push(ms);
    }
    let mut cpu = [0.; 2];
    let mut reference = None;
    for (timing, exec) in cpu.iter_mut().zip([Exec::Sequential, Exec::Parallel]) {
        let mut times = Vec::new();
        for rep in 0..=reps {
            let start = Instant::now();
            let e = paths::price(
                &Model::Heston { params: h, scheme },
                f,
                t,
                steps,
                &payoff,
                &Sim {
                    paths: n.into(),
                    seed,
                    exec,
                },
            )?;
            if rep > 0 {
                times.push(start.elapsed().as_secs_f64() * 1000.);
            }
            ensure!(reference.is_none_or(|r| r == e), "CPU modes disagree");
            reference = Some(e);
        }
        *timing = median(&mut times);
    }
    let reference = reference.context("missing CPU estimate")?;
    println!(
        "scheme,payoff,paths,steps,reps,seed,width,paths_per_thread,forward,strike,expiry,barrier,v0,kappa,theta,xi,rho,gpu_price,gpu_se,device_ms,wall_ms,seq_ms,rayon_ms,cpu_price,cpu_se,paired_paths,paired_max_abs,paired_bias,barrier_flips,probe_mean_steps"
    );
    println!(
        "{scheme:?},{name},{n},{steps},{reps},{seed},{width},{per_thread},{f},{k},{t},{barrier},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        h.v0,
        h.kappa,
        h.theta,
        h.xi,
        h.rho,
        first.mean,
        first.se(n),
        median(&mut device),
        median(&mut host),
        cpu[0],
        cpu[1],
        reference.price,
        reference.std_err,
        v.paths,
        v.max_error,
        v.bias,
        v.flips,
        v.mean_steps
    );
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires physical Metal device"]
    fn device_path_cases() -> Result<()> {
        let m = Metal::new()?;
        let price = |spec: &str| {
            experiment(
                &m,
                &spec
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
        };
        let asian = price("euler asian 259 1 1 17 32 4")?;
        assert_eq!(asian, price("euler call 259 1 1 17 32 4")?);
        price("qe put 513 9 2 41 64 2")?;
        let barrier = price("qe barrier 130 23 1 42 32 1 100 80 0.4 105")?;
        assert_eq!(
            barrier,
            price("qe barrier-early 130 23 1 42 32 1 100 80 0.4 105")?
        );
        assert_eq!(
            price("euler barrier-early 17 8 1 5 32 1 100 80 0.4 100")?.mean,
            0.
        );
        assert_eq!(
            price("euler asian 17 8 1 5 32 1 100 80 0.4 101 0 0 0 0 1")?.mean,
            20.
        );
        Ok(())
    }
}
