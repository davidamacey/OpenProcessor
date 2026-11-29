//! The seeded pictures of the golden tests (`scripts/codegen/frame_engine_signals_goldens.py`).

/// The generator's `pattern`, then its mode: a hash of `(x, y, channel)` in 32-bit arithmetic.
pub fn picture(w: usize, h: usize, mode: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h as u64 {
        for x in 0..w as u64 {
            for c in 0..3u64 {
                let v = (x * 73_856_093) ^ (y * 19_349_663) ^ (c * 83_492_791);
                let v = ((v & 0xFFFF_FFFF) * 2_654_435_761) & 0xFFFF_FFFF;
                let byte = (v >> 24) as u8;
                out.push(match mode {
                    "noise" => byte,
                    "dark" => byte >> 3,
                    "bright" => 255 - (byte >> 3),
                    other => panic!("unknown mode {other}"),
                });
            }
        }
    }
    out
}
