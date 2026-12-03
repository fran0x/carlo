#[cfg(target_os = "macos")]
mod metal;

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    metal::run()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Native Metal requires macOS and a Metal-capable GPU.");
    std::process::exit(1);
}
