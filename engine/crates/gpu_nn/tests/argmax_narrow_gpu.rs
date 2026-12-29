//! The narrow arg-max (`norm_argmax_small_f32`, one thread a row) on a real card: byte for byte the
//! block-per-row entry it takes over from and the host references, across the row length where the
//! launcher changes form.
//!
//! Needs `--features kernels` with the `norm` area built and `CUDAKIT_REQUIRE_GPU=1`.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test argmax_narrow_gpu -- --ignored`

use cudakit::Error;
use gpu_nn::kernels::norm::{ARGMAX_NARROW_MAX, Norm};
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_nn::reference::select::{argmax, argmax_small};

/// `rows` rows of `d` scores: many ties, NaN, both zeros and both infinities, rows of one kind
/// throughout, and rows whose maximum is at the last and at the first index.
fn hard_rows(d: usize, rows: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(rows * d);
    for row in 0..rows {
        for i in 0..d {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            out.push(match (row % 9, state % 11) {
                (1, _) => f32::NEG_INFINITY,
                (2, v) => {
                    if v.is_multiple_of(2) {
                        0.0
                    } else {
                        -0.0
                    }
                }
                (3, _) => i as f32,
                (4, _) => -(i as f32),
                (0, _) | (_, 0) => f32::NAN,
                (_, 1) => f32::NEG_INFINITY,
                (_, 2) => -0.0,
                (_, 3) => 0.0,
                (_, 4) => f32::INFINITY,
                (_, v) => (v as f32 - 7.0) / 4.0,
            });
        }
    }
    out
}

/// A selection with each score as its bits, so `-0.0` against `+0.0` counts.
fn bits(selection: &[(u32, f32)]) -> Vec<(u32, u32)> {
    selection
        .iter()
        .map(|(index, score)| (*index, score.to_bits()))
        .collect()
}

/// What the card writes for every row of `d` scores of `x`, by the entry [`Norm::argmax`] picks or,
/// with `by_blocks`, by the block-per-row entry.
fn on_card(
    (runtime, norm): (&NnRuntime, &Norm),
    x: &[f32],
    d: usize,
    by_blocks: bool,
) -> Result<Vec<(u32, u32)>, Error> {
    let stream = runtime.stream();
    let rows = x.len() / d;
    let dx = stream.clone_htod(x)?;
    let mut index = stream.alloc_zeros::<u32>(rows)?;
    let mut value = stream.alloc_zeros::<f32>(rows)?;
    if by_blocks {
        norm.argmax_by_blocks(
            stream,
            &dx.as_view(),
            d,
            &mut index.as_view_mut(),
            &mut value.as_view_mut(),
        )?;
    } else {
        norm.argmax(
            stream,
            &dx.as_view(),
            d,
            &mut index.as_view_mut(),
            &mut value.as_view_mut(),
        )?;
    }
    Ok(stream
        .clone_dtoh(&index)?
        .into_iter()
        .zip(stream.clone_dtoh(&value)?)
        .map(|(id, score)| (id, score.to_bits()))
        .collect())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_narrow_arg_max_writes_the_bytes_of_the_block_per_row_entry() -> Result<(), Error> {
    gpu_parity::inputs::require_gpu_switch();
    let runtime = open_runtime(0, Options::default())?;
    let norm = Norm::load(&runtime)?;
    // 600 rows are two whole blocks of the one-thread form and part of a third.
    let rows = 600;
    for (d, seed) in [
        (1, 41),
        (2, 43),
        (7, 47),
        (80, 53),
        (255, 59),
        (ARGMAX_NARROW_MAX, 61),
        (ARGMAX_NARROW_MAX + 1, 67),
    ] {
        let x = hard_rows(d, rows, seed);
        let got = on_card((&runtime, &norm), &x, d, false)?;
        assert_eq!(got, on_card((&runtime, &norm), &x, d, true)?, "d {d}");
        assert_eq!(got, bits(&argmax(&x, d)), "d {d}");
        assert_eq!(got, bits(&argmax_small(&x, d)), "d {d}");
    }
    Ok(())
}
