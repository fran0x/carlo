//! Time generation into reusable output, then export one sample for diagnostics.
use anyhow::{Context, Result, ensure};
use carlo::CHUNKS;
use carlo_bench::{median, philox};
use rand::rngs::SmallRng;
use rand::{Rng, RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use rayon::prelude::*;
use std::io::{BufWriter, Write};
use std::time::Instant;

fn sample(rng: &mut impl Rng, stage: &str, values: &mut [f64]) {
    match stage {
        "raw" => values.fill_with(|| f64::from(rng.next_u32())),
        "uniform" => values.fill_with(|| rng.random()),
        _ => values.fill_with(|| rng.sample(StandardNormal)),
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [generator, stage, mode, n, reps, seed, output] = args.as_slice() else {
        anyhow::bail!("expected generator stage mode paths repetitions seed output");
    };
    let n: usize = n.parse()?;
    let reps: usize = reps.parse()?;
    let seed: u64 = seed.parse()?;
    ensure!(
        n > 1 && n <= u32::MAX as usize && reps > 0,
        "invalid dimensions"
    );
    ensure!(
        matches!(generator.as_str(), "ChaCha8" | "SmallRng" | "Philox"),
        "unknown generator"
    );
    ensure!(
        matches!(stage.as_str(), "raw" | "uniform" | "normal"),
        "unknown stage"
    );
    ensure!(
        matches!(mode.as_str(), "sequential" | "parallel"),
        "unknown mode"
    );
    let mut buffer = vec![0.; n];
    let count = CHUNKS as usize;
    let mut rest = buffer.as_mut_slice();
    let mut chunks = Vec::new();
    for c in 0..count {
        let start = n - rest.len();
        let (part, next) = rest.split_at_mut(n / count + usize::from(c < n % count));
        chunks.push((c, start, part));
        rest = next;
    }
    let generate = |chunk: &mut (usize, usize, &mut [f64])| {
        let (id, offset, out) = chunk;
        match generator.as_str() {
            "ChaCha8" => {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                rng.set_stream(*id as u64);
                sample(&mut rng, stage, out);
            }
            "SmallRng" => sample(
                &mut SmallRng::seed_from_u64(seed.wrapping_add(*id as u64)),
                stage,
                out,
            ),
            _ => {
                for (i, v) in out.iter_mut().enumerate() {
                    let path = (*offset + i) as u32;
                    *v = match stage.as_str() {
                        "normal" => f64::from(philox::normal(path, seed, 0, 0)),
                        "uniform" => {
                            f64::from(philox::uniform(philox::philox([path, 0, 0, 0], seed)[0]))
                        }
                        _ => f64::from(philox::philox([path, 0, 0, 0], seed)[0]),
                    };
                }
            }
        }
    };
    let mut times = Vec::new();
    for _ in 0..=reps {
        let start = Instant::now();
        if mode == "parallel" {
            chunks.par_iter_mut().for_each(generate);
        } else {
            chunks.iter_mut().for_each(generate);
        }
        times.push(start.elapsed().as_secs_f64() * 1000.);
        std::hint::black_box(&chunks);
    }
    if generator == "ChaCha8" && stage == "normal" {
        let mut reference = vec![0.; n];
        carlo::gbm_normals(&mut reference, seed);
        ensure!(reference == buffer, "production stream mismatch");
    }
    let mut file = BufWriter::new(std::fs::File::create(output).context("open sample output")?);
    for value in buffer {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    let first = times.remove(0);
    let warm = median(&mut times);
    println!("first_ms,median_ms,p95_ms,p99_ms");
    let tail = |p: usize| {
        if reps >= 100 {
            times[(p * reps).div_ceil(100) - 1].to_string()
        } else {
            String::new()
        }
    };
    println!("{first},{warm},{},{}", tail(95), tail(99));
    Ok(())
}
