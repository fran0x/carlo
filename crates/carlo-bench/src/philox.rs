//! FP32 host reference for the Metal counter and Gaussian transformation.
pub fn philox(mut c: [u32; 4], seed: u64) -> [u32; 4] {
    let (mut lo, mut hi) = (seed as u32, (seed >> 32) as u32);
    for _ in 0..10 {
        let a = 0xd2511f53 * u64::from(c[0]);
        let b = 0xcd9e8d57 * u64::from(c[2]);
        c = [
            (b >> 32) as u32 ^ c[1] ^ lo,
            b as u32,
            (a >> 32) as u32 ^ c[3] ^ hi,
            a as u32,
        ];
        lo = lo.wrapping_add(0x9e3779b9);
        hi = hi.wrapping_add(0xbb67ae85);
    }
    c
}

pub fn uniform(word: u32) -> f32 {
    ((word >> 9) as f32 + 0.5) / 8388608.0
}

pub fn normal(i: u32, seed: u64, step: u32, dim: u32) -> f32 {
    let [a, b, ..] = philox([i, 0, step, dim], seed);
    (-2.0 * uniform(a).ln()).sqrt() * (std::f32::consts::TAU * uniform(b)).cos()
}
