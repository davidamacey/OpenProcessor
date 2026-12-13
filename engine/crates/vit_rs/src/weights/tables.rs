//! The two tables that depend on the shape bucket: the absolute position embedding resampled to
//! the bucket's grid, and the 2-D rotary tables of the bucket's grid (`(rows, columns)`, not
//! necessarily square).
//!
//! Both follow `core/vision_encoder/pe.py` and `rope.py` of `perception_models` at the commit the
//! export image pins (3e352cc): `VisionTransformer._sample_abs_posemb` (`F.interpolate`,
//! `mode="bilinear"`, `align_corners=False`, no antialiasing, the class row kept) and
//! `Rope2D.update_grid` (positions `1..=grid`, the class token's angles zero, the x-axis angles
//! first). The tables are produced in `PyTorch`'s interleaved channel order and re-ordered by
//! [`head_permutation`], the shipped channel permutation of `export/pe_rope_layout.py`.

/// Channel order that moves the even channels of a head before the odd ones
/// (`export/pe_rope_layout.py::head_permutation`).
#[must_use]
pub fn head_permutation(head_dim: usize) -> Vec<usize> {
    (0..head_dim)
        .step_by(2)
        .chain((1..head_dim).step_by(2))
        .collect()
}

/// `table` (`[g_in * g_in][c]`, row-major, rows of the grid in raster order) resampled to
/// `g_out.0 * g_out.1` rows (`(rows, columns)`) exactly as `torch.nn.functional.interpolate(...,
/// size=g_out, mode="bilinear", align_corners=False)` does: along each axis the source coordinate of
/// output `o` is `(o + 0.5) * g_in / g_out_axis - 0.5` clamped at 0, and the two neighbours are
/// weighted by its fraction; a size that does not change is returned as it is.
///
/// # Panics
///
/// When `table` is shorter than `g_in * g_in * c`.
#[must_use]
pub fn interpolate_grid(table: &[f32], g_in: usize, g_out: (usize, usize), c: usize) -> Vec<f32> {
    if g_out == (g_in, g_in) {
        return table[..g_in * g_in * c].to_vec();
    }
    let (rows_out, cols_out) = g_out;
    // The axis map of PyTorch's `area_pixel_compute_source_index`: the two source indices and
    // the weight of the second, for output `o` of an axis of `n` outputs.
    let axis = |o: usize, n: usize| -> (usize, usize, f32) {
        let scale = g_in as f32 / n as f32;
        let source = ((o as f32 + 0.5) * scale - 0.5).max(0.0);
        let first = (source as usize).min(g_in - 1);
        let second = (first + 1).min(g_in - 1);
        (first, second, source - first as f32)
    };
    let mut out = Vec::with_capacity(rows_out * cols_out * c);
    for y in 0..rows_out {
        let (y0, y1, wy) = axis(y, rows_out);
        for x in 0..cols_out {
            let (x0, x1, wx) = axis(x, cols_out);
            for ch in 0..c {
                let at = |r: usize, q: usize| table[(r * g_in + q) * c + ch];
                let top = at(y0, x0) * (1.0 - wx) + at(y0, x1) * wx;
                let bottom = at(y1, x0) * (1.0 - wx) + at(y1, x1) * wx;
                out.push(top * (1.0 - wy) + bottom * wy);
            }
        }
    }
    out
}

/// The rotary angles of a `grid.0 * grid.1` patch grid (`(rows, columns)`) behind a class token,
/// `[tokens][head_dim]` in `PyTorch`'s interleaved channel order: channel `c < head_dim / 2` carries
/// the column index (plus one) times frequency `c / 2`, channel `head_dim / 2 + c` the row index
/// likewise; the class token's row is zero. The patches are in raster order, one row after another
/// (`Rope2D.update_grid` expands the row frequencies over the columns and the column frequencies over
/// the rows, then flattens the rows first).
///
/// `RotaryEmbedding(dim = head_dim / 2)` has `dim / 2` frequencies `theta^(-2i / dim)`, each
/// repeated for the two channels of a pair.
#[must_use]
pub fn rope_angles(head_dim: usize, grid: (usize, usize), theta: f64) -> Vec<f64> {
    let dim = head_dim / 2;
    let freqs: Vec<f64> = (0..dim / 2)
        .map(|i| 1.0 / theta.powf(2.0 * i as f64 / dim as f64))
        .collect();
    let (rows, cols) = grid;
    let mut out = vec![0.0; head_dim]; // the class token
    for row in 0..rows {
        for col in 0..cols {
            let (y, x) = ((row + 1) as f64, (col + 1) as f64);
            out.extend((0..dim).map(|c| x * freqs[c / 2]));
            out.extend((0..dim).map(|c| y * freqs[c / 2]));
        }
    }
    out
}

/// `(cos, sin)` of `angles`, `[tokens][head_dim]` each, in the interleaved order of `PyTorch`.
#[must_use]
pub fn rope_tables_interleaved(
    head_dim: usize,
    grid: (usize, usize),
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let angles = rope_angles(head_dim, grid, theta);
    (
        angles.iter().map(|a| a.cos() as f32).collect(),
        angles.iter().map(|a| a.sin() as f32).collect(),
    )
}

/// The same tables with every token's channels in the shipped half-split order.
#[must_use]
pub fn rope_tables_half_split(
    head_dim: usize,
    grid: (usize, usize),
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let (cos, sin) = rope_tables_interleaved(head_dim, grid, theta);
    let order = head_permutation(head_dim);
    let permute = |table: &[f32]| -> Vec<f32> {
        table
            .chunks(head_dim)
            .flat_map(|row| order.iter().map(|c| row[*c]))
            .collect()
    };
    (permute(&cos), permute(&sin))
}
