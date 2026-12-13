//! The program's input: the 146 points of a face, centred and scaled as the model's first operators do
//! (`MEAN`, `SUB`, `MUL`, `SUM`, `SQRT`, `MEAN`, `DIV` of the source graph), in two rows of padded
//! channels.

use super::POINTS;
use crate::builder::padded;

/// Rows of the program's input: x and y, padded to eight.
pub const INPUT_ROWS: usize = padded(2);

/// Channels of the program's input: the points, padded to a multiple of eight.
pub const INPUT_CHANNELS: usize = padded(POINTS);

/// `f32` values of one image's input.
pub const INPUT_VALUES: usize = INPUT_ROWS * INPUT_CHANNELS;

/// The points centred on their mean and divided by the mean of their distances to it, each sum in
/// the order of the source graph (point by point, `f32`).
///
/// # Errors
///
/// A message for other than [`POINTS`] points or a point that is not finite.
pub fn normalise(points: &[[f32; 2]]) -> Result<Vec<[f32; 2]>, String> {
    if points.len() != POINTS {
        return Err(format!("{} points, {POINTS} expected", points.len()));
    }
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err("a landmark that is not finite".into());
    }
    let n = POINTS as f32;
    let mean = |axis: usize| points.iter().map(|p| p[axis]).sum::<f32>() / n;
    let centre = [mean(0), mean(1)];
    let shifted: Vec<[f32; 2]> = points
        .iter()
        .map(|p| [p[0] - centre[0], p[1] - centre[1]])
        .collect();
    let spread = shifted
        .iter()
        .map(|p| (p[0] * p[0] + p[1] * p[1]).sqrt())
        .sum::<f32>()
        / n;
    Ok(shifted
        .iter()
        .map(|p| [p[0] / spread, p[1] / spread])
        .collect())
}

/// The input of one image: [`INPUT_VALUES`] values, x of the normalised points in row 0, y in row 1,
/// zeros everywhere else.
///
/// # Errors
///
/// As [`normalise`].
pub fn input_values(points: &[[f32; 2]]) -> Result<Vec<f32>, String> {
    let unit = normalise(points)?;
    let mut out = vec![0.0; INPUT_VALUES];
    for (i, p) in unit.iter().enumerate() {
        out[i] = p[0];
        out[INPUT_CHANNELS + i] = p[1];
    }
    Ok(out)
}
