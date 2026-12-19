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

use crate::SpecError;
use crate::graph::{MAX_SIDE, MAX_WIDTH, MIN_SIDE, MIN_WIDTH};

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

/// Most recogniser widths a session keeps lowered beyond the ones it was loaded with; the one used
/// least recently is dropped first when another is needed.
pub const MAX_LAZY: usize = 32;

/// Most detector shapes a session keeps lowered beyond the ones it was loaded with. A photo library
/// asks for a few dozen (the live plan's shapes of COCO: 44 for S1's 2,000 photos, 67 for val2017's
/// 5,000), and a shape dropped and asked for again costs its load once more (about 0.7 s on the
/// detector's one runner thread) where a held one costs about 25 MiB of graphs on the card.
pub const MAX_LAZY_DET: usize = 64;

/// What [`ShapeSlots`] holds a value per: a shape, or a shape and a batch size. Keys of one network
/// share its lazy cap.
pub trait SlotKey: Copy + PartialEq {
    /// The most lazy keys of this key's network held at once.
    fn max_lazy(self) -> usize;

    /// Whether `other` counts against the same cap.
    fn same_network(self, other: Self) -> bool;
}

impl SlotKey for Shape {
    fn max_lazy(self) -> usize {
        match self {
            Self::Det { .. } => MAX_LAZY_DET,
            Self::Rec { .. } => MAX_LAZY,
        }
    }

    fn same_network(self, other: Self) -> bool {
        matches!(
            (self, other),
            (Self::Det { .. }, Self::Det { .. }) | (Self::Rec { .. }, Self::Rec { .. })
        )
    }
}

/// A shape at one batch size: the key of a session that binds one execution context per
/// `(shape, batch)` on first use (the `TensorRT` range engines), capped as its shape's network.
impl SlotKey for (Shape, usize) {
    fn max_lazy(self) -> usize {
        self.0.max_lazy()
    }

    fn same_network(self, other: Self) -> bool {
        self.0.same_network(other.0)
    }
}

struct Slot<T, K> {
    shape: K,
    pinned: bool,
    used: u64,
    value: T,
}

/// What a session holds per shape: the shapes it was loaded with stay, and any other valid shape
/// of the network is made on its first call and kept up to the network's cap ([`MAX_LAZY_DET`]
/// detector shapes, [`MAX_LAZY`] recogniser widths).
///
/// The networks accept every size of their range (the `TensorRT` engines took any multiple of 32
/// up to 1920 and any width up to 2048), and what PaddleOCR's own preprocess asks for follows the
/// photo, so no table fixed beforehand covers it. A call is never run at a near shape: the shape
/// asked for is the one made.
///
/// The key is a [`Shape`] by default; a session that holds one value per shape and batch size keys
/// its slots by `(Shape, usize)` under the same caps.
pub struct ShapeSlots<T, K = Shape> {
    slots: Vec<Slot<T, K>>,
    tick: u64,
}

impl<T, K: SlotKey> ShapeSlots<T, K> {
    /// The slots of the keys a session is loaded with, which are never dropped.
    #[must_use]
    pub fn new(warm: impl IntoIterator<Item = (K, T)>) -> Self {
        let slots = warm
            .into_iter()
            .map(|(shape, value)| Slot {
                shape,
                pinned: true,
                used: 0,
                value,
            })
            .collect();
        Self { slots, tick: 0 }
    }

    /// The keys held, loaded ones first.
    #[must_use]
    pub fn shapes(&self) -> Vec<K> {
        self.slots.iter().map(|s| s.shape).collect()
    }

    /// The value held for `shape`, if any.
    #[must_use]
    pub fn get(&self, shape: K) -> Option<&T> {
        self.slots
            .iter()
            .find(|s| s.shape == shape)
            .map(|s| &s.value)
    }

    /// The value of `shape`, made by `make` when it is not held.
    ///
    /// # Errors
    ///
    /// What `make` answers; nothing is held for a shape that failed.
    pub fn get_or_make<E>(
        &mut self,
        shape: K,
        make: impl FnOnce() -> Result<T, E>,
    ) -> Result<&mut T, E> {
        self.tick += 1;
        let held = self.slots.iter().position(|s| s.shape == shape);
        let at = if let Some(at) = held {
            at
        } else {
            let value = make()?;
            self.drop_least_recent(shape);
            self.slots.push(Slot {
                shape,
                pinned: false,
                used: 0,
                value,
            });
            self.slots.len() - 1
        };
        let slot = &mut self.slots[at];
        slot.used = self.tick;
        Ok(&mut slot.value)
    }

    /// Makes room for `incoming`: the least recently used lazy shape of its network goes when the
    /// network's cap is reached.
    fn drop_least_recent(&mut self, incoming: K) {
        let lazy = |s: &Slot<T, K>| !s.pinned && s.shape.same_network(incoming);
        if self.slots.iter().filter(|s| lazy(s)).count() < incoming.max_lazy() {
            return;
        }
        if let Some(oldest) = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| lazy(s))
            .min_by_key(|(_, s)| s.used)
            .map(|(i, _)| i)
        {
            self.slots.remove(oldest);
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
#[cfg(any(test, feature = "test-support"))]
pub fn batch_limit(
    program: &gpu_nn::net::Program,
    budget: u64,
    cap: usize,
) -> Result<usize, gpu_runtime::PlanError> {
    let mut best = 1;
    for batch in 2..=cap {
        if crate::plan::arena(program, batch)?.total_bytes > budget {
            break;
        }
        best = batch;
    }
    Ok(best)
}
