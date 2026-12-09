//! Synthetic frames for the visual tracker's tests: a noisy background and textured objects whose
//! texture is a function of the object's id and of the position inside its box, so an object keeps
//! its look when it moves or changes size.

use gpu_track::BBox;
use gpu_track::dcf::RgbFrame;

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// A value in 0 to 1 from three integers.
fn unit(a: u64, b: u64, c: u64) -> f32 {
    (mix(a ^ mix(b ^ mix(c))) >> 40) as f32 / (1u64 << 24) as f32
}

/// A `width x height` background: a slow colour gradient and per-pixel noise.
pub fn background(width: usize, height: usize) -> Vec<u8> {
    let mut data = vec![0u8; width * height * 3];
    for y in 0..height {
        for x in 0..width {
            let noise = unit(x as u64, y as u64, 99) * 28.0;
            let base = [
                70.0 + 40.0 * (x as f32 / width as f32),
                95.0 + 30.0 * (y as f32 / height as f32),
                110.0 + 20.0 * ((x + y) as f32 / (width + height) as f32),
            ];
            for (c, b) in base.iter().enumerate() {
                data[(y * width + x) * 3 + c] = (b + noise).clamp(0.0, 255.0) as u8;
            }
        }
    }
    data
}

/// Value noise: a random lattice of `cells x cells` values for `(id, channel)`, interpolated with a
/// smooth step, at `(u, v)` in 0 to 1.
fn smooth(id: u64, channel: u64, cells: u32, u: f32, v: f32) -> f32 {
    let (x, y) = (u * cells as f32, v * cells as f32);
    let (x0, y0) = (x.floor(), y.floor());
    let step = |t: f32| t * t * (3.0 - 2.0 * t);
    let (fx, fy) = (step(x - x0), step(y - y0));
    let at = |dx: u64, dy: u64| unit(id * 31 + channel, x0 as u64 + dx, y0 as u64 + dy);
    let top = at(0, 0) + (at(1, 0) - at(0, 0)) * fx;
    let bottom = at(0, 1) + (at(1, 1) - at(0, 1)) * fx;
    top + (bottom - top) * fy
}

/// The colour of object `id` at `(u, v)` in 0 to 1 over its box: smooth random fields at two scales
/// per channel, so the object has structure a few feature pixels across and nothing at the frame's
/// pixel scale.
pub fn texture(id: u64, u: f32, v: f32) -> [u8; 3] {
    let mut out = [0u8; 3];
    for (c, px) in out.iter_mut().enumerate() {
        let field = 0.6 * smooth(id, c as u64, 3, u, v) + 0.4 * smooth(id, 10 + c as u64, 7, u, v);
        *px = (40.0 + 190.0 * field).clamp(0.0, 255.0) as u8;
    }
    out
}

/// Paints object `id` over `bbox` (the part inside the frame).
pub fn paint(data: &mut [u8], (width, height): (usize, usize), bbox: &BBox, id: u64) {
    let x0 = bbox.left.floor().max(0.0) as usize;
    let y0 = bbox.top.floor().max(0.0) as usize;
    let x1 = ((bbox.left + bbox.width).ceil().max(0.0) as usize).min(width);
    let y1 = ((bbox.top + bbox.height).ceil().max(0.0) as usize).min(height);
    for y in y0..y1 {
        for x in x0..x1 {
            let u = (x as f32 + 0.5 - bbox.left) / bbox.width;
            let v = (y as f32 + 0.5 - bbox.top) / bbox.height;
            if (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v) {
                let px = texture(id, u, v);
                data[(y * width + x) * 3..(y * width + x) * 3 + 3].copy_from_slice(&px);
            }
        }
    }
}

/// A frame: the background with each `(box, id)` painted in order.
pub fn render(background: &[u8], size: (usize, usize), objects: &[(BBox, u64)]) -> RgbFrame {
    let mut data = background.to_vec();
    for (bbox, id) in objects {
        paint(&mut data, size, bbox, *id);
    }
    RgbFrame::new(size.0, size.1, data).expect("the buffer matches the size")
}
