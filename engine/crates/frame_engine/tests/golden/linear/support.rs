//! The seeded source pictures of the linear-light goldens, formula for formula the ones
//! `scripts/codegen/frame_engine_pixel_goldens.py` (`pattern`) builds. Included by the tests with
//! `#[path = "golden/linear/support.rs"] mod patterns;`: no test target of its own.

/// The byte of pixel `(x, y)` channel `c` from a hash of the position in 32-bit arithmetic.
fn hash_byte(x: u64, y: u64, c: u64) -> i64 {
    let v = (x * 73_856_093) ^ (y * 19_349_663) ^ (c * 83_492_791);
    let v = ((v & 0xFFFF_FFFF) * 2_654_435_761) & 0xFFFF_FFFF;
    (v >> 24) as i64
}

/// The value of pattern `name` at pixel `(x, y)`, channel `c`, of a `w x h` picture.
fn value(name: &str, w: i64, h: i64, x: i64, y: i64, c: i64) -> i64 {
    match name {
        "stripes" => {
            if x % 2 == 0 {
                255
            } else {
                0
            }
        }
        "checker" => ((x / 3 + y / 3) % 2) * 255,
        "ramp" => {
            let base = (x * 255) / (w - 1);
            if c == 1 { 255 - base } else { base }
        }
        "gradient_noise" => {
            let base = (x * 200) / w + (y * 55) / h;
            let noise = hash_byte(x as u64, y as u64, c as u64) >> 4;
            (base + noise - 8).clamp(0, 255)
        }
        "dark_detail" => {
            if x % 5 == 0 {
                220
            } else {
                20 + 4 * c
            }
        }
        "bright_detail" => {
            if x % 5 == 0 {
                35
            } else {
                235 - 4 * c
            }
        }
        "colour_stripes" => {
            if x % 3 == c {
                255
            } else {
                0
            }
        }
        "line_on_black" => {
            if x == w / 2 {
                255
            } else {
                0
            }
        }
        "line_on_grey" => {
            if x == w / 2 {
                255
            } else {
                100
            }
        }
        "flat_grey" => 117,
        "noise" => hash_byte(x as u64, y as u64, c as u64),
        other => panic!("unknown pattern {other}"),
    }
}

/// The interleaved RGB picture of pattern `name`, `w x h`.
pub fn make(name: &str, w: usize, h: usize) -> Vec<u8> {
    let (wi, hi) = (w as i64, h as i64);
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..hi {
        for x in 0..wi {
            for c in 0..3 {
                out.push(u8::try_from(value(name, wi, hi, x, y, c)).expect("a byte"));
            }
        }
    }
    out
}

/// One public photo and its reference renditions as `frame_engine_pixel_goldens.py --photos` wrote
/// them: the photo's size and pixels, and `(long side, reference RGB)` for each rendition.
pub struct PhotoRef {
    /// The file stem.
    pub stem: String,
    /// Width and height of the photo.
    pub size: (u32, u32),
    /// The photo's interleaved RGB.
    pub rgb: Vec<u8>,
    /// The reference renditions: long side and interleaved RGB.
    pub renditions: Vec<(u32, Vec<u8>)>,
}

/// Every photo of the folder `OP_LINEAR_PHOTO_REFS` names, in name order.
pub fn photo_refs() -> Vec<PhotoRef> {
    let dir = gpu_parity::inputs::required(
        "OP_LINEAR_PHOTO_REFS",
        "the folder of the linear-light renditions of the public photos (scripts/codegen/frame_engine_colour_goldens.py makes it)",
    );
    let mut stems: Vec<String> = std::fs::read_dir(&dir)
        .expect("the folder")
        .filter_map(|e| {
            let name = e.ok()?.file_name().into_string().ok()?;
            name.strip_suffix(".size").map(str::to_owned)
        })
        .collect();
    stems.sort();
    stems
        .into_iter()
        .map(|stem| {
            let at = |suffix: &str| std::path::Path::new(&dir).join(format!("{stem}{suffix}"));
            let size_text = std::fs::read_to_string(at(".size")).expect("size");
            let mut it = size_text
                .split_whitespace()
                .map(|v| v.parse::<u32>().expect("number"));
            let size = (it.next().expect("w"), it.next().expect("h"));
            let renditions = [360_u32, 720, 1600]
                .into_iter()
                .filter_map(|side| Some((side, std::fs::read(at(&format!("_{side}.rgb"))).ok()?)))
                .collect();
            PhotoRef {
                rgb: std::fs::read(at(".rgb")).expect("photo"),
                size,
                renditions,
                stem,
            }
        })
        .collect()
}
