//! The time of the narrow arg-max (`norm_argmax_small_f32`, one thread a row) against the
//! block-per-row entry on a detector's class scores: `batch x 8400` rows (the anchors of a 640 x 640
//! input) of 80 classes and of [`ARGMAX_NARROW_MAX`], at a batch of 1 and of 8. A sample is the CUDA
//! events around several launches, a figure the median of 50 samples after a warm-up. The two forms
//! are timed in the order narrow, block, block, narrow, so a drifting card shows as two unequal
//! lines of one form. What the figures decide is the value of `ARGMAX_NARROW_MAX`.
//!
//! A measurement, not a check: a plain `main` (`harness = false`,
//! <https://doc.rust-lang.org/cargo/reference/cargo-targets.html#the-harness-field>) that prints times and
//! asserts nothing; it needs `CUDAKIT_REQUIRE_GPU=1`, as every device program. Run it several times,
//! on a card nothing else uses:
//! `CUDAKIT_REQUIRE_GPU=1 cargo bench -p gpu_nn --features kernels --bench argmax_speed`

use std::sync::Arc;

use cudakit::Error;
use cudakit::cudarc::driver::{CudaSlice, CudaStream};
use gpu_nn::kernels::norm::{ARGMAX_NARROW_MAX, Norm};

#[expect(
    dead_code,
    reason = "the bench draws values with `values`; the numerics tests use the rest of the helpers"
)]
#[path = "../tests/common/mod.rs"]
mod common;

mod timing;

use common::values;
use timing::{median_us, open};

const ANCHORS: usize = 8400;
const CLASSES: [usize; 2] = [80, ARGMAX_NARROW_MAX];

/// The median time of one arg-max over the `rows` rows of `d` scores of `x`: by the entry
/// [`Norm::argmax`] picks for that width, or with `by_blocks` by the block-per-row entry.
fn time(
    (stream, norm): (&Arc<CudaStream>, &Norm),
    x: &CudaSlice<f32>,
    (rows, d): (usize, usize),
    by_blocks: bool,
) -> Result<f64, Error> {
    let mut index = stream.alloc_zeros::<u32>(rows)?;
    let mut value = stream.alloc_zeros::<f32>(rows)?;
    median_us(stream, &mut || {
        let (x, mut index, mut value) = (x.as_view(), index.as_view_mut(), value.as_view_mut());
        if by_blocks {
            norm.argmax_by_blocks(stream, &x, d, &mut index, &mut value)
        } else {
            norm.argmax(stream, &x, d, &mut index, &mut value)
        }
    })
}

fn main() -> Result<(), Error> {
    let runtime = open()?;
    let norm = Norm::load(&runtime)?;
    let stream = runtime.stream();
    for batch in [1, 8] {
        for d in CLASSES {
            let rows = batch * ANCHORS;
            let x = stream.clone_htod(&values(rows * d, 1, 0.0, 1.0))?;
            for by_blocks in [false, true, true, false] {
                let us = time((stream, &norm), &x, (rows, d), by_blocks)?;
                // the launcher takes the block entry for a row above its limit, asked or not
                let narrow = !by_blocks && d <= ARGMAX_NARROW_MAX;
                let form = if narrow { "narrow" } else { "block" };
                println!("ARGMAXTIME batch {batch} rows {rows} classes {d} {form}: {us:.1} us");
            }
        }
    }
    Ok(())
}
