//! Shared-input host control for the arithmetic delegated to the GPU.
use anyhow::{Result, ensure};
use carlo_gpu_pricing::{Case, measure};
use rayon::prelude::*;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        matches!(
            args.first().map(String::as_str),
            Some("sequential" | "parallel")
        ),
        "expected sequential or parallel followed by GBM arguments"
    );
    let parallel = args[0] == "parallel";
    let c = Case::parse(&args[1..])?;
    let [f, k, d, v, sign] = c.constants();
    let payoff = |z: f32| ((f * (d + v * z).exp() - k) * sign).max(0.);
    eprintln!("CPU FP32 arithmetic, Rayon={parallel}");
    measure(&c, |z, out| {
        if parallel {
            out.par_iter_mut().zip(z).for_each(|(y, &z)| *y = payoff(z));
        } else {
            for (y, &z) in out.iter_mut().zip(z) {
                *y = payoff(z);
            }
        }
        Ok(None)
    })
}
