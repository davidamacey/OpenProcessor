//! What the host does with an answer: the detector's `[rows][16]` cells into the probability map,
//! the recogniser's probabilities into each column's best class and its probability.
//!
//! DB boxes, Clipper and the CTC collapse stay in `frame_engine`; these are the shapes they read.

/// One image's detector answer `[(h / 4) * (w / 4)][16]` as the probability map `[h][w]`.
///
/// Channel `(dy1 * 2 + dx1) * 4 + (dy2 * 2 + dx2)` of cell `(y, x)` is the pixel
/// `(4y + 2 dy1 + dy2, 4x + 2 dx1 + dx2)`: the two transposed convolutions' phases.
///
/// # Panics
///
/// When `raw` is not `h / 4 * w / 4 * 16` values.
#[must_use]
pub fn unshuffle_map(raw: &[f32], (h, w): (usize, usize)) -> Vec<f32> {
    let (ch, cw) = (h / 4, w / 4);
    assert_eq!(raw.len(), ch * cw * 16, "a cell map of the wrong size");
    let mut out = vec![0.0; h * w];
    for y in 0..ch {
        for x in 0..cw {
            let cell = &raw[(y * cw + x) * 16..(y * cw + x + 1) * 16];
            for (channel, value) in cell.iter().enumerate() {
                let (g1, g2) = (channel / 4, channel % 4);
                let row = 4 * y + 2 * (g1 / 2) + g2 / 2;
                let col = 4 * x + 2 * (g1 % 2) + g2 % 2;
                out[row * w + col] = *value;
            }
        }
    }
    out
}

/// The best class of each column and its probability, over the first `classes` of the `padded`
/// columns of each row: the first maximum, as `ArgMax` and `numpy.argmax` take it.
///
/// # Panics
///
/// When `probabilities` is not whole rows of `padded` values or `classes` exceeds `padded`.
#[must_use]
pub fn best_classes(
    probabilities: &[f32],
    (classes, padded): (usize, usize),
) -> (Vec<u32>, Vec<f32>) {
    assert!(
        classes > 0 && classes <= padded && probabilities.len().is_multiple_of(padded),
        "rows of the wrong size"
    );
    probabilities
        .chunks(padded)
        .map(|row| {
            let mut best = (0u32, f32::NEG_INFINITY);
            for (i, v) in row[..classes].iter().enumerate() {
                if *v > best.1 {
                    best = (u32::try_from(i).unwrap_or(u32::MAX), *v);
                }
            }
            best
        })
        .unzip()
}
