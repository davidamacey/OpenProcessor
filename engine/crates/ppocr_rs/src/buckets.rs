//! Shape buckets: the input sizes the two networks are built for, and the planning of a set of
//! requests into batches that share one.
//!
//! `TensorRT` served the detector at batch 1 (one profile, one call per photo). The native detector
//! is one program per input size, so photos of the same size batch and photos of different sizes
//! never do; the recogniser's lines are already padded to a common width per call by the frame
//! engine's own batch planning (`branches/ocr/lines.rs`), and a batch is a set of calls of one
//! width. The input is never resized or padded here: a different size is a different program, so a
//! result is the one the source graph gives for that input.

use std::collections::HashMap;

use gpu_nn::net::Program;

use crate::SpecError;
use crate::graph::{MAX_SIDE, MAX_WIDTH, MIN_SIDE, MIN_WIDTH};
use crate::plan;

/// The input shape of one call, without the batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Shape {
    /// The detector: height and width, each a multiple of 32.
    Det {
        /// Height in pixels.
        h: usize,
        /// Width in pixels.
        w: usize,
    },
    /// The recogniser: 48 rows by `w` columns.
    Rec {
        /// Width in pixels.
        w: usize,
    },
}

impl Shape {
    /// The detector's shape for `h x w`.
    ///
    /// # Errors
    ///
    /// [`SpecError::Shape`] for a side that is not a multiple of 32 in `32..=1920`.
    pub fn det(h: usize, w: usize) -> Result<Self, SpecError> {
        for side in [h, w] {
            if !side.is_multiple_of(32) || !(MIN_SIDE..=MAX_SIDE).contains(&side) {
                return Err(SpecError::Shape(format!(
                    "{h}x{w}: each side must be a multiple of 32 from {MIN_SIDE} to {MAX_SIDE}"
                )));
            }
        }
        Ok(Self::Det { h, w })
    }

    /// The recogniser's shape for a line `w` columns wide.
    ///
    /// # Errors
    ///
    /// [`SpecError::Shape`] for a width outside `16..=2048`.
    pub fn rec(w: usize) -> Result<Self, SpecError> {
        if !(MIN_WIDTH..=MAX_WIDTH).contains(&w) {
            return Err(SpecError::Shape(format!(
                "width {w}: from {MIN_WIDTH} to {MAX_WIDTH}"
            )));
        }
        Ok(Self::Rec { w })
    }

    /// Bytes of one image's `uint8` planes.
    #[must_use]
    pub fn input_bytes(&self) -> usize {
        match *self {
            Self::Det { h, w } => 3 * h * w,
            Self::Rec { w } => 3 * crate::spec::REC_HEIGHT * w,
        }
    }
}

/// Calls that run as one batch: they share a shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    /// The shape every call has.
    pub shape: Shape,
    /// Indices into the requests, in request order.
    pub indices: Vec<usize>,
}

/// Groups `requests` by shape, in order of first appearance, and cuts each group into batches of at
/// most `max_batch` calls (a zero is one: a call is never refused for the cap).
#[must_use]
pub fn plan_batches(requests: &[Shape], max_batch: usize) -> Vec<Batch> {
    let cap = max_batch.max(1);
    let mut order: Vec<Shape> = Vec::new();
    let mut groups: HashMap<Shape, Vec<usize>> = HashMap::new();
    for (i, shape) in requests.iter().enumerate() {
        groups
            .entry(*shape)
            .or_insert_with(|| {
                order.push(*shape);
                Vec::new()
            })
            .push(i);
    }
    order
        .into_iter()
        .flat_map(|shape| {
            groups.remove(&shape).into_iter().flat_map(move |all| {
                all.chunks(cap)
                    .map(|c| Batch {
                        shape,
                        indices: c.to_vec(),
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect()
}

/// The largest batch up to `cap` whose activations fit `budget` bytes, at least 1 (a program whose
/// one image does not fit the budget is the governor's to refuse, not this function's).
///
/// # Errors
///
/// [`gpu_runtime::PlanError`] when a plan's size overflows.
pub fn batch_limit(
    program: &Program,
    budget: u64,
    cap: usize,
) -> Result<usize, gpu_runtime::PlanError> {
    let mut best = 1;
    for batch in 2..=cap {
        if plan::arena(program, batch)?.total_bytes > budget {
            break;
        }
        best = batch;
    }
    Ok(best)
}
