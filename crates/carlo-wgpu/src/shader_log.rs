//! wgpu-hal emits the actual Naga-generated MSL at debug level on macOS.
use log::{Log, Metadata, Record};

struct ShaderLog;
impl Log for ShaderLog {
    fn enabled(&self, meta: &Metadata<'_>) -> bool {
        meta.target().starts_with("wgpu_hal::metal") && meta.level() <= log::Level::Debug
    }
    fn log(&self, record: &Record<'_>) {
        if self.enabled(record.metadata()) {
            eprintln!("{}", record.args());
        }
    }
    fn flush(&self) {}
}
pub fn enable() -> anyhow::Result<()> {
    log::set_logger(&ShaderLog).map_err(|e| anyhow::anyhow!("{e}"))?;
    log::set_max_level(log::LevelFilter::Debug);
    Ok(())
}
