use super::{Dispatch, Metal, Params, upload};
use anyhow::{Result, ensure};
use carlo_bench::{Case, StageClock, median, moments};
use objc2_metal::MTLComputePipelineState;
use std::time::Instant;

pub(super) use carlo_bench::philox::normal;
#[cfg(test)]
use carlo_bench::philox::{philox, uniform};

pub(super) fn stream(seed: u64, step: u32, dim: u32) -> [u32; 4] {
    [seed as u32, (seed >> 32) as u32, step, dim]
}

pub(super) fn dispatch<'a>(
    m: &'a Metal,
    c: &Case,
    name: &str,
    step: u32,
    dim: u32,
) -> Result<Dispatch<'a>> {
    let pipeline = m.pipeline(name)?;
    ensure!(
        c.width as usize <= pipeline.maxTotalThreadsPerThreadgroup()
            && u64::from(c.n.div_ceil(c.width)) * u64::from(c.width) <= 1u64 << 32,
        "unsupported grid"
    );
    let buffers = [m.buffer(4)?, m.buffer(4)?, m.buffer(c.n as usize)?];
    upload(&buffers[0], &stream(c.seed, step, dim));
    Ok(Dispatch {
        metal: m,
        pipeline,
        buffers,
        width: c.width as usize,
        reduce: false,
        params: Params::from(c),
    })
}

/// Time the existing normals-only dispatch. File output is outside both timers.
pub(super) fn samples(m: &Metal, args: &[String]) -> Result<()> {
    use std::io::{BufWriter, Write};
    let (path, args) = args
        .split_first()
        .ok_or_else(|| anyhow::anyhow!("expected output file and GBM arguments"))?;
    let c = Case::parse(args)?;
    let d = dispatch(m, &c, "normals_philox", 0, 0)?;
    let mut clock = StageClock::from_env();
    let mut wall = Vec::new();
    let mut device = Vec::new();
    let mut first = 0.;
    let mut reference = Vec::new();
    for rep in 0..=c.reps {
        let start = Instant::now();
        let kernel = d.execute(&mut clock)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        if rep == 0 {
            first = elapsed;
            reference.extend_from_slice(d.output());
        } else {
            ensure!(
                reference == d.output(),
                "Philox stream changed between dispatches"
            );
            wall.push(elapsed);
            device.push(kernel);
        }
    }
    let mut out = BufWriter::new(std::fs::File::create(path)?);
    for value in reference {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()?;
    let warm = median(&mut wall);
    let tail = |p: usize| {
        if c.reps >= 100 {
            wall[(p * c.reps).div_ceil(100) - 1].to_string()
        } else {
            String::new()
        }
    };
    println!("first_ms,median_ms,device_ms,p95_ms,p99_ms");
    println!(
        "{first},{warm},{},{},{}",
        median(&mut device),
        tail(95),
        tail(99)
    );
    Ok(())
}

/// Price directly from the shared payoff buffer, with no CPU sample generation.
pub(super) fn price(m: &Metal, c: &Case) -> Result<()> {
    let fused = dispatch(m, c, "gbm_philox", 0, 0)?;
    let mut clock = StageClock::from_env();
    let mut elapsed = Vec::new();
    let mut estimate = None;
    for rep in 0..=c.reps {
        let start = Instant::now();
        clock.restart();
        fused.execute(&mut clock)?;
        let current = moments(fused.output());
        let wall = start.elapsed().as_secs_f64() * 1000.;
        ensure!(
            current.0.is_finite() && current.1.is_finite(),
            "non-finite estimate"
        );
        if let Some(first) = estimate {
            ensure!(current == first, "fixed-seed estimate changed");
        }
        estimate = Some(current);
        if rep > 0 {
            elapsed.push(wall);
        }
    }
    let (price, se) = estimate.expect("the warmup always runs");
    println!(
        "price={price:.9} se={se:.9} total_ms={:.6}",
        median(&mut elapsed)
    );
    Ok(())
}

pub(super) fn benchmark(m: &Metal, c: &Case) -> Result<()> {
    let normals = dispatch(m, c, "normals_philox", 0, 0)?;
    let staged = super::shared_gbm(m, c)?;
    let fused = dispatch(m, c, "gbm_philox", 0, 0)?;
    let mut clock = StageClock::from_env();
    let mut host = vec![0.; c.n as usize];
    let mut payoffs = host.clone();
    let mut times: [Vec<f64>; 7] = Default::default();
    let mut first = None;
    let mut paired = 0.;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.;
    for rep in 0..=c.reps {
        let start = Instant::now();
        for (i, z) in host.iter_mut().enumerate() {
            *z = normal(i as u32, c.seed, 0, 0);
        }
        std::hint::black_box(&host);
        let cpu = ms(start);
        upload(&staged.buffers[0], &host);
        clock.restart();
        staged.execute(&mut clock)?;
        payoffs.copy_from_slice(staged.output());
        let staged_estimate = std::hint::black_box(moments(&payoffs));
        let staged_total = ms(start);
        let start = Instant::now();
        clock.restart();
        let rng = normals.execute(&mut clock)?;
        let rng_wall = ms(start);
        let start = Instant::now();
        clock.restart();
        let kernel = fused.execute(&mut clock)?;
        payoffs.copy_from_slice(fused.output());
        let reduce = Instant::now();
        let (price, se) = moments(&payoffs);
        let reduce_ms = ms(reduce);
        let total = ms(start);
        if rep == 0 {
            let drift = -0.5 * c.sigma * c.sigma * c.opt.t;
            let vol = c.sigma * c.opt.t.sqrt();
            for ((&z, &device_z), &y) in host.iter().zip(normals.output()).zip(&payoffs) {
                ensure!((z - device_z).abs() < 4e-6, "Gaussian transform mismatch");
                let terminal = c.forward * (drift + vol * f64::from(z)).exp();
                let expected = c.opt.payoff(terminal);
                let error = f64::from(y) - expected;
                ensure!(
                    terminal.is_finite()
                        && y.is_finite()
                        && error.abs() < 1e-5 * terminal.max(c.opt.k),
                    "paired payoff mismatch"
                );
                paired += error / c.n as f64;
            }
            ensure!(
                (staged_estimate.0 - price).abs() <= 1e-5 * c.forward.max(price),
                "host and device Philox pricing disagreement"
            );
            first = Some((price, se));
        } else {
            ensure!(first == Some((price, se)), "fixed-seed estimate changed");
            for (bucket, value) in
                times
                    .iter_mut()
                    .zip([cpu, staged_total, rng, rng_wall, kernel, reduce_ms, total])
            {
                bucket.push(value);
            }
        }
    }
    let [cpu, staged_total, rng, rng_wall, kernel, reduce, total] =
        times.each_mut().map(|x| median(x));
    let (price, se) = first.expect("the warmup always runs");
    println!(
        "paths,width,reps,seed,right,cpu_philox_ms,host_philox_pricing_ms,gpu_rng_device_ms,gpu_rng_host_ms,fused_device_ms,reduce_ms,total_ms,price,se,paired_error"
    );
    println!(
        "{},{},{},{},{:?},{cpu:.6},{staged_total:.6},{rng:.6},{rng_wall:.6},{kernel:.6},{reduce:.6},{total:.6},{price:.9},{se:.9},{paired:.9}",
        c.n, c.width, c.reps, c.seed, c.opt.right
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    // Random123 tests/kat_vectors: zero, all ones and digits of pi.
    const VECTORS: [([u32; 4], u64, [u32; 4]); 3] = [
        ([0; 4], 0, [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]),
        (
            [u32::MAX; 4],
            u64::MAX,
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd],
        ),
        (
            [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
            0x299f31d0a4093822,
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1],
        ),
    ];

    #[test]
    fn known_answers_and_open_interval() {
        for (c, k, y) in VECTORS {
            assert_eq!(philox(c, k), y);
        }
        assert!(uniform(0) > 0. && uniform(u32::MAX) < 1.);
    }

    #[test]
    #[ignore = "requires physical Metal device"]
    fn device_streams() -> Result<()> {
        let m = Metal::new()?;
        let mut c = Case::parse(&[])?;
        let mut clock = StageClock::from_env();
        c.n = 4;
        for (counter, key, expected) in VECTORS {
            c.seed = key;
            let d = dispatch(&m, &c, "philox_vector", 0, 0)?;
            upload(&d.buffers[1], &counter);
            d.execute(&mut clock)?;
            assert!(d.output().iter().map(|x| x.to_bits()).eq(expected));
        }
        c.seed = 0x1234567800000042;
        c.n = 100003;
        let mut sample = |width, step, dim| -> Result<Vec<f32>> {
            let mut cfg = Case::parse(&[])?;
            cfg.n = c.n;
            cfg.seed = c.seed;
            cfg.width = width;
            let d = dispatch(&m, &cfg, "normals_philox", step, dim)?;
            d.execute(&mut clock)?;
            Ok(d.output().to_vec())
        };
        let x = sample(32, 7, 9)?;
        for width in [32, 64, 128, 256, 512] {
            assert_eq!(x, sample(width, 7, 9)?);
        }
        for (step, dim) in [(7, 10), (8, 9)] {
            let y = sample(128, step, dim)?;
            let (mx, sx) = moments(&x);
            let (my, sy) = moments(&y);
            let cov = x
                .iter()
                .zip(&y)
                .map(|(&a, &b)| (f64::from(a) - mx) * (f64::from(b) - my))
                .sum::<f64>()
                / (x.len() - 1) as f64;
            let corr = cov / (sx * sy * x.len() as f64);
            eprintln!("step={step} dim={dim} correlation={corr:.6}");
            assert!(corr.abs() < 0.02, "correlation {corr}");
            for (i, &z) in y.iter().enumerate() {
                assert!((z - normal(i as u32, c.seed, step, dim)).abs() < 4e-6);
            }
        }
        let (mean, se) = moments(&x);
        let var = se * se * x.len() as f64;
        eprintln!("mean={mean:.6} variance={var:.6}");
        assert!(mean.abs() < 0.02 && (var - 1.).abs() < 0.03);
        let mut sorted = x;
        sorted.sort_by(f32::total_cmp);
        for (p, q) in [(0.01, -2.32635), (0.5, 0.), (0.99, 2.32635)] {
            let observed = sorted[(p * (sorted.len() - 1) as f64) as usize];
            eprintln!("quantile={p} observed={observed:.6}");
            assert!((observed - q).abs() < 0.06);
        }
        for args in ["257 32 2 17 call", "257 128 2 73 put"] {
            let args = args
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let cfg = Case::parse(&args)?;
            benchmark(&m, &cfg)?;
            price(&m, &cfg)?;
        }
        Ok(())
    }
}
