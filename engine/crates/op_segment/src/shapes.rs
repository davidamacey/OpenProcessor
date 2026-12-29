//! One object's clicks, and the model they are asked of (plan 39 sections B1a and D4).
//!
//! A picture arrives as the 1008x1008 square the model reads. It is encoded once, and every click on it
//! is answered from that embedding, as the author of sam3rs shows it
//! (<https://docs.rs/sam3rs/0.4.0/sam3rs/struct.Sam3.html#method.segment_points_batch>).
//!
//! That call fills holes up to 256 cells of the model's 288x288 grid, so it can paint over an exclude
//! point in a small gap. A shape that this happens to is asked again through the crate's video call on a
//! video of one frame ([`Sam3::track`]), which fills nothing.

use std::ops::Deref;

use sam3rs::{Detection, Detections, MaskBuffer, PointMasks, PointPrompt, RgbImage, Sam3};

/// The side of the square picture the model reads.
pub const SQUARE_SIDE: usize = 1008;
/// The side of the grid the model draws a mask on.
pub const LOW_RES_SIDE: usize = 288;
/// The most shapes of one call of the model, which bounds its full-size masks. The crate takes twice
/// as many ([`sam3rs::POINT_BATCH`]), but that takes 352 MiB more of the card than 32 words do.
pub const SHAPES_PER_CALL: usize = 8;
const _: () = assert!(SHAPES_PER_CALL <= sam3rs::POINT_BATCH);
/// The most points of one shape, include and exclude together. Following an object through a video takes
/// 16 at most and a box counts as two, so prompts that work on a picture work on a video.
pub const MAX_SHAPE_POINTS: usize = 14;

/// One object's clicks. Points are 0.0 to 1.0 of the displayed picture.
#[derive(Clone)]
pub struct Shape {
    /// Points on the object; at least one.
    pub include: Vec<[f32; 2]>,
    /// Points that are not on the object.
    pub exclude: Vec<[f32; 2]>,
}

impl Shape {
    /// What is wrong with the shape, without a coordinate; `None` for one the model can take.
    pub(crate) fn fault(&self) -> Option<String> {
        if self.include.is_empty() {
            return Some("no include point".into());
        }
        if self.include.len() + self.exclude.len() > MAX_SHAPE_POINTS {
            return Some(format!("more than {MAX_SHAPE_POINTS} points"));
        }
        let mut values = self.include.iter().chain(&self.exclude).flatten();
        (!values.all(|v| (0.0..=1.0).contains(v))).then(|| "a point outside 0.0 to 1.0".into())
    }

    /// The clicks in the square's pixels, include points first; `None` for a shape with a [`Self::fault`].
    pub(crate) fn clicks(&self) -> Option<Vec<PointPrompt>> {
        let side = SQUARE_SIDE as f32;
        let include = self.include.iter().map(|point| (point, true));
        let exclude = self.exclude.iter().map(|point| (point, false));
        include
            .chain(exclude)
            // the crate's error text holds the coordinates, so it is dropped
            .map(|(&[x, y], positive)| PointPrompt::new(x * side, y * side, positive).ok())
            .collect()
    }
}

/// What one object's clicks gave on a video of one frame.
#[derive(Debug, Clone)]
pub struct TrackedMask {
    /// Whether the model says the object is there.
    pub present: bool,
    /// The predicted overlap of the mask kept.
    pub overlap: f32,
    /// [`LOW_RES_SIDE`] squared values, above 0 the object: what the runs are written from.
    pub low_res: Vec<f32>,
    /// [`SQUARE_SIDE`] squared bytes, nonzero the object: what the outline is traced on.
    pub mask: Vec<u8>,
}

/// The model over one square picture. The real one is [`Sam3`], the tests' is a stub.
///
/// Every error is the model's own text. It can hold words and click coordinates.
pub trait SquareModel {
    /// The features of one encoded picture, kept on the card.
    type Embedding;
    /// Masks one after the other: [`SQUARE_SIDE`] squared bytes each, nonzero the object.
    type Masks: Deref<Target = [u8]>;

    /// Encode a picture. This is the slow step.
    ///
    /// # Errors
    ///
    /// The model's own error text.
    fn encode(&self, square: &RgbImage) -> Result<Self::Embedding, String>;

    /// Every instance that matches `text`, and one mask per instance.
    ///
    /// # Errors
    ///
    /// The model's own error text.
    fn detect(
        &self,
        embedding: &Self::Embedding,
        text: &str,
    ) -> Result<(Vec<Detection>, Self::Masks), String>;

    /// The predicted overlap and the mask of each object clicked, small holes filled. The clicks are in
    /// the square's pixels, and `objects` holds at most [`SHAPES_PER_CALL`].
    ///
    /// # Errors
    ///
    /// The model's own error text.
    fn click(
        &self,
        embedding: &Self::Embedding,
        objects: &[&[PointPrompt]],
    ) -> Result<(Vec<f32>, Self::Masks), String>;

    /// The mask of each object clicked by the rule of the model's own tracker: one pass, no hole filled.
    /// It encodes the picture again, once for all of `objects`, which holds at most [`SHAPES_PER_CALL`].
    ///
    /// # Errors
    ///
    /// The model's own error text.
    fn click_unfilled(
        &self,
        square: &RgbImage,
        objects: &[Vec<PointPrompt>],
    ) -> Result<Vec<TrackedMask>, String>;
}

impl SquareModel for Sam3 {
    type Embedding = sam3rs::Embedding;
    type Masks = MaskBuffer;

    fn encode(&self, square: &RgbImage) -> Result<Self::Embedding, String> {
        Self::encode(self, square).map_err(|e| format!("{e:#}"))
    }

    fn detect(
        &self,
        embedding: &Self::Embedding,
        text: &str,
    ) -> Result<(Vec<Detection>, MaskBuffer), String> {
        Self::detect(self, embedding, text, &[])
            .map(Detections::into_parts)
            .map_err(|e| format!("{e:#}"))
    }

    fn click(
        &self,
        embedding: &Self::Embedding,
        objects: &[&[PointPrompt]],
    ) -> Result<(Vec<f32>, MaskBuffer), String> {
        self.segment_points_batch(embedding, objects)
            .map(PointMasks::into_parts)
            .map_err(|e| format!("{e:#}"))
    }

    fn click_unfilled(
        &self,
        square: &RgbImage,
        objects: &[Vec<PointPrompt>],
    ) -> Result<Vec<TrackedMask>, String> {
        // The tracker is dropped with this statement.
        let frame = self
            .track(square, objects, 1)
            .map_err(|e| format!("{e:#}"))?
            .1;
        frame
            .objects
            .into_iter()
            .map(|object| {
                let overlap = object
                    .ious
                    .get(object.chosen)
                    .copied()
                    .ok_or_else(|| "no predicted overlap for the mask kept".to_owned())?;
                Ok(TrackedMask {
                    present: object.score > 0.0,
                    overlap,
                    low_res: object.low_res,
                    mask: object.mask,
                })
            })
            .collect()
    }
}
