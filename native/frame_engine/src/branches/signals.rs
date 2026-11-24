//! `signals`: the five sums that give how sharp and how well exposed a photo is (lane Q1).
//!
//! The definitions are run R5's (`scripts/research/photo_quality/signals.py`): the integer grey
//! `(9798 r + 19235 g + 3735 b + 16384) >> 15` (BT.601, the grey of `kernels/prep.cu`'s `lap_sums`),
//! the 4-neighbour Laplacian with the border mirrored without repeating the edge pixel, and the
//! exposure counts of grey values at or below [`EXPOSURE_LOW`] and at or above [`EXPOSURE_HIGH`].
//! [`host_sums`] is the CPU reference the device's sums are checked against
//! (`tests/golden_signals.rs` holds it to numpy's integers).

/// Integers in the `quality_sums` output: pixels, Laplacian sum, Laplacian sum of squares, dark
/// count, bright count.
pub const QUALITY_SUMS: usize = 5;
/// A grey value at or below this is dark (`EXPOSURE_LOW` of R5).
pub const EXPOSURE_LOW: i32 = 5;
/// A grey value at or above this is bright (`EXPOSURE_HIGH` of R5).
pub const EXPOSURE_HIGH: i32 = 250;

/// The grey of one RGB pixel (`grey_bt601` of R5).
fn grey(rgb: &[u8; 3]) -> i32 {
    (i32::from(rgb[0]) * 9798 + i32::from(rgb[1]) * 19235 + i32::from(rgb[2]) * 3735 + 16384) >> 15
}

/// The index a neighbour `i` of an axis of `n` pixels reads: mirrored without repeating the edge
/// (`refl` of `prep.cu`), the pixel itself on a one-pixel axis.
fn mirror(i: i64, n: i64) -> usize {
    let k = if n == 1 {
        0
    } else if i < 0 {
        -i
    } else if i >= n {
        2 * n - 2 - i
    } else {
        i
    };
    usize::try_from(k).unwrap_or(0)
}

/// `[pixels, Laplacian sum, Laplacian sum of squares, dark, bright]` of a `w x h` interleaved RGB
/// picture: the integers the device answers as `quality_sums`, on the CPU.
///
/// # Errors
///
/// The picture is empty, or `rgb` is not `w * h * 3` bytes.
pub fn host_sums(rgb: &[u8], w: usize, h: usize) -> Result<[i64; QUALITY_SUMS], String> {
    let pixels = w.checked_mul(h).filter(|p| *p > 0);
    let wanted = pixels.and_then(|p| p.checked_mul(3));
    let Some((pixels, wanted)) = pixels.zip(wanted) else {
        return Err(format!("a {w} x {h} picture has no pixels"));
    };
    if rgb.len() != wanted {
        return Err(format!(
            "a {w} x {h} RGB picture is {wanted} bytes, not {}",
            rgb.len()
        ));
    }
    let greys: Vec<i32> = rgb.as_chunks::<3>().0.iter().map(grey).collect();
    let (mut sum, mut squares, mut dark, mut bright) = (0_i64, 0_i64, 0_i64, 0_i64);
    let (wi, hi) = (w as i64, h as i64);
    for y in 0..h {
        for x in 0..w {
            let c = greys[y * w + x];
            let at = |xx: usize, yy: usize| greys[yy * w + xx];
            let lap = at(mirror(x as i64 - 1, wi), y)
                + at(mirror(x as i64 + 1, wi), y)
                + at(x, mirror(y as i64 - 1, hi))
                + at(x, mirror(y as i64 + 1, hi))
                - 4 * c;
            sum += i64::from(lap);
            squares += i64::from(lap) * i64::from(lap);
            dark += i64::from(c <= EXPOSURE_LOW);
            bright += i64::from(c >= EXPOSURE_HIGH);
        }
    }
    Ok([pixels as i64, sum, squares, dark, bright])
}
