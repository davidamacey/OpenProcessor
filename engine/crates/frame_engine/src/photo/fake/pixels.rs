//! What the resample kernels write, on the host, for the one input the fake makes real.

use crate::branches::derivatives::taps;
use crate::kernels::Resample;

/// A slice of `len` bytes after `resamples` of the upright `w x h` frame `rgb`: `resample_h` and
/// `resample_v` of `kernels/prep.cu`, each output summed over the same weights in the same order. A pixel
/// outside the frame reads 0.
pub(super) fn written(
    rgb: &[u8],
    (w, h): (u32, u32),
    len: usize,
    resamples: &[Resample],
) -> Vec<u8> {
    let mut out = vec![0; len];
    let (w, h) = (i64::from(w), i64::from(h));
    let sample = |x: i64, y: i64, c: usize| {
        let inside = (0..w).contains(&x) && (0..h).contains(&y);
        let at = usize::try_from(3 * (y * w + x)).unwrap_or(0) + c;
        if inside { f32::from(rgb[at]) } else { 0.0 }
    };
    for r in resamples {
        let xs = taps(&r.x_key().weights().expect("the columns' weights"));
        let ys = taps(&r.y_key().weights().expect("the rows' weights"));
        let [x0, y0, _, rows] = r.roi;
        let across: Vec<[f32; 3]> = (y0..y0 + rows)
            .flat_map(|y| {
                xs.iter().map(move |(first, weights)| {
                    std::array::from_fn(|c| {
                        (x0 + *first as i64..)
                            .zip(weights)
                            .fold(0.0, |sum, (x, w)| sum + w * sample(x, y, c))
                    })
                })
            })
            .collect();
        for (oy, (first, weights)) in ys.iter().enumerate() {
            for ox in 0..xs.len() {
                let sum = (*first..).zip(weights).fold([0.0; 3], |sum, (y, w)| {
                    let read: [f32; 3] = across[y * xs.len() + ox];
                    std::array::from_fn(|c| sum[c] + w * read[c])
                });
                for (plane, sum) in (0..).zip(sum) {
                    let at = plane * r.plane + oy as i64 * r.row_stride + ox as i64;
                    let at = usize::try_from(at).expect("in the slice") + r.dst_offset;
                    out[at] = sum.round_ties_even().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}
