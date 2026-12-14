//! The row-compaction kernel (`norm_rows_above_f32`) on a device against the oracle: the rows it
//! keeps are exactly the rows at or above the floor (as a set, since it writes them in the order
//! its warps reach the counter), the counts are exact even past the cap, and a slot past the
//! count is left alone.
//!
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- norm_rows::`

use cudakit::Error;
use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::norm::{Norm, RowsShape};
use gpu_nn::reference::select::rows_above;

use crate::common::values;
use crate::device::open;

/// A matrix of `batch * rows` rows of `width` floats: random values, the key column made of a few
/// repeated levels (so ties at the floor are common) and some NaN.
fn matrix(shape: RowsShape, key: usize, seed: u32) -> Vec<f32> {
    let RowsShape { batch, rows, width } = shape;
    let mut data = values(batch * rows * width, seed, -2.0, 2.0);
    let levels = [0.0f32, 0.25, 0.5, 0.5, 0.75, 1.0];
    for (i, row) in data.chunks_exact_mut(width).enumerate() {
        row[key] = match i % 17 {
            0 => f32::NAN,
            1 => f32::NEG_INFINITY,
            2 => f32::INFINITY,
            m => levels[(i * 7 + m) % levels.len()],
        };
    }
    data
}

struct Kept {
    count: u32,
    /// `(row index, values)` of the written rows, sorted by index.
    rows: Vec<(usize, Vec<f32>)>,
}

fn run(
    runtime: &NnRuntime,
    kernel: &Norm,
    src: &[f32],
    shape: RowsShape,
    (key, floor, cap): (usize, f32, usize),
) -> Result<Vec<Kept>, Error> {
    let stream = runtime.stream();
    let d_src = stream.clone_htod(src)?;
    // Poisoned, to show what the kernel does not write.
    let mut d_out = stream.clone_htod(&vec![
        f32::from_bits(0xDEAD_BEEF);
        shape.batch * cap * (shape.width + 1)
    ])?;
    let mut d_counts = stream.alloc_zeros::<u32>(shape.batch)?;
    kernel.rows_above(
        stream,
        &d_src.as_view(),
        shape,
        (key, floor, cap),
        &mut d_out.as_view_mut(),
        &mut d_counts.as_view_mut(),
    )?;
    let (out, counts) = (stream.clone_dtoh(&d_out)?, stream.clone_dtoh(&d_counts)?);
    let stride = shape.width + 1;
    Ok((0..shape.batch)
        .map(|i| {
            let written = (counts[i] as usize).min(cap);
            let slots = &out[i * cap * stride..(i + 1) * cap * stride];
            let mut rows: Vec<(usize, Vec<f32>)> = slots
                .chunks_exact(stride)
                .take(written)
                .map(|s| (s[0].to_bits() as usize, s[1..].to_vec()))
                .collect();
            rows.sort_by_key(|(index, _)| *index);
            // Slots past the count are untouched.
            assert!(
                slots
                    .chunks_exact(stride)
                    .skip(written)
                    .all(|s| s.iter().all(|v| v.to_bits() == 0xDEAD_BEEF)),
                "image {i}: a slot past the count was written"
            );
            Kept {
                count: counts[i],
                rows,
            }
        })
        .collect())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_kept_rows_are_the_oracles_rows_when_they_fit_the_cap() -> Result<(), Error> {
    let runtime = open()?;
    let kernel = Norm::load(&runtime)?;
    // Rows past one block, a width past a warp, a key not in the first column.
    for (shape, key, floor, seed) in [
        (
            RowsShape {
                batch: 3,
                rows: 16_800,
                width: 15,
            },
            4,
            0.5,
            11,
        ),
        (
            RowsShape {
                batch: 2,
                rows: 1000,
                width: 40,
            },
            39,
            0.75,
            12,
        ),
        (
            RowsShape {
                batch: 5,
                rows: 37,
                width: 1,
            },
            0,
            0.0,
            13,
        ),
        (
            RowsShape {
                batch: 1,
                rows: 256,
                width: 3,
            },
            2,
            f32::NEG_INFINITY,
            14,
        ),
    ] {
        let src = matrix(shape, key, seed);
        let per_image = shape.rows * shape.width;
        let cap = shape.rows;
        let kept = run(&runtime, &kernel, &src, shape, (key, floor, cap))?;
        for (i, k) in kept.iter().enumerate() {
            let image = &src[i * per_image..(i + 1) * per_image];
            let want = rows_above(image, shape.width, key, floor);
            assert_eq!(k.count as usize, want.len(), "{shape:?} image {i}: count");
            let got: Vec<usize> = k.rows.iter().map(|(r, _)| *r).collect();
            assert_eq!(got, want, "{shape:?} image {i}: rows");
            for (r, values) in &k.rows {
                assert_eq!(
                    values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    image[r * shape.width..(r + 1) * shape.width]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "{shape:?} image {i} row {r}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn past_the_cap_the_count_is_still_exact_and_the_rows_are_distinct_kept_rows() -> Result<(), Error>
{
    let runtime = open()?;
    let kernel = Norm::load(&runtime)?;
    let shape = RowsShape {
        batch: 2,
        rows: 5000,
        width: 15,
    };
    let (key, floor, cap) = (4, 0.25, 100);
    let src = matrix(shape, key, 21);
    let per_image = shape.rows * shape.width;
    let kept = run(&runtime, &kernel, &src, shape, (key, floor, cap))?;
    for (i, k) in kept.iter().enumerate() {
        let image = &src[i * per_image..(i + 1) * per_image];
        let want = rows_above(image, shape.width, key, floor);
        assert!(want.len() > cap, "the case must overflow the cap");
        assert_eq!(k.count as usize, want.len(), "image {i}: count");
        assert_eq!(k.rows.len(), cap);
        let mut previous = None;
        for (r, values) in &k.rows {
            assert!(
                want.binary_search(r).is_ok(),
                "image {i}: row {r} is not kept"
            );
            assert_ne!(previous, Some(*r), "image {i}: row {r} twice");
            previous = Some(*r);
            assert_eq!(
                values[key].to_bits(),
                image[r * shape.width + key].to_bits()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_launch_that_cannot_be_read_is_refused() -> Result<(), Error> {
    let runtime = open()?;
    let kernel = Norm::load(&runtime)?;
    let stream = runtime.stream();
    let shape = RowsShape {
        batch: 1,
        rows: 4,
        width: 3,
    };
    let d_src = stream.clone_htod(&[0.0f32; 12])?;
    let mut d_out = stream.alloc_zeros::<f32>(2 * 4)?;
    let mut d_counts = stream.alloc_zeros::<u32>(1)?;
    let mut launch = |shape: RowsShape, key: usize, floor: f32, cap: usize| {
        kernel.rows_above(
            stream,
            &d_src.as_view(),
            shape,
            (key, floor, cap),
            &mut d_out.as_view_mut(),
            &mut d_counts.as_view_mut(),
        )
    };
    assert!(launch(shape, 3, 0.0, 2).is_err(), "key outside the row");
    assert!(launch(shape, 0, f32::NAN, 2).is_err(), "NaN floor");
    assert!(launch(shape, 0, 0.0, 0).is_err(), "no cap");
    assert!(
        launch(shape, 0, 0.0, 3).is_err(),
        "out sized for another cap"
    );
    assert!(
        launch(RowsShape { rows: 5, ..shape }, 0, 0.0, 2).is_err(),
        "src sized for another shape"
    );
    launch(shape, 0, 0.0, 2)?;
    Ok(())
}
