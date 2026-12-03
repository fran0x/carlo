#[cfg(target_os = "macos")]
mod metal;

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    anyhow::ensure!(args.first().is_some_and(|x| x == "gbm"), "expected gbm");
    metal::run(&carlo_gpu_pricing::Case::parse(&args[1..])?)
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("This CubeCL experiment requires the Metal MSL compiler on macOS.");
    std::process::exit(1);
}
