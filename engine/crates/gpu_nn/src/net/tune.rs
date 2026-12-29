//! Tile choice of the FP16 convolution (K1), per layer shape, for every family that runs on the
//! tensor cores (shared by `yolors` and `faces_rs`).
//!
//! A convolution layer runs as an implicit GEMM `C[M, N] = A[M, K] * B[N, K]^T` with `M` the
//! output pixels, `N` the output channels and `K = k * k * channels`. The block tile (`BM x BN`)
//! and its warp grid change only how the work is cut up, never the order in which one output
//! element's products are summed (the `K` axis is walked in steps of 16 whatever the tile), so
//! the choice cannot change an output bit and batch invariance (BI-1) does not depend on it.
//!
//! The layer key ([`ConvKey`]) is the **layer shape of one image** and never holds the batch size;
//! the tile is chosen **for the batch the program is lowered for**, because the batch is what fills
//! the card: the rows of the implicit GEMM are `M = batch * oh * ow`, so ArcFace's 14 x 14 layers
//! (196 rows per face) need a 32 x 32 tile at batch 1 and 64 x 128 at batch 32. The heuristic is
//! yolo.cu's rule on `M` ([`choose`]); a measured entry is held per layer shape **and batch bucket**
//! ([`BatchBucket`]: 1, 2 to 8, 9 and more), so a table measured on a card says which tile won at
//! the batches it was measured for. The choice cannot change a bit (above), so a session lowered for
//! several batch sizes runs each size with its own tiles and batch invariance (BI-1) is untouched.
//!
//! A table on disk is one JSON object: the `format`, the `card` it was written for, the measured
//! `entries` and the `test_arms` a test turns on (empty in a product file). A file of another
//! format, with an unknown tile or arm, or read for another card ([`TuneTable::check_card`]) is
//! refused.
//!
//! Sources: yolo.cu `engine/engine.cu` (MIT, `runOp`, the `LAUNCH_TILE` choice and `wide`
//! rule); the measured rejections of the card's phase-2 preamble (64x256 tiles, `cp.async.ca`,
//! two-pass im2col) are not offered as candidates.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::cuda::TileChoice;
use super::{Conv, ConvKind, Program, Step};
use crate::kernels::NnRuntime;
use crate::kernels::convmma::Tile;

/// The shape of one convolution layer for one image: what a tile is chosen by. It has no batch
/// size on purpose (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ConvKey {
    /// Input channels of the layer.
    pub c_in: usize,
    /// Output channels.
    pub c_out: usize,
    /// Kernel side.
    pub k: usize,
    /// Stride.
    pub stride: usize,
    /// Padding.
    pub pad: usize,
    /// Output height and width.
    pub out_hw: (usize, usize),
    /// Whether the epilogue adds a residual.
    pub residual: bool,
}

impl ConvKey {
    /// The key of a dense convolution step; `None` for a depthwise one, which K1 does not run.
    #[must_use]
    pub fn of(conv: &Conv) -> Option<Self> {
        if conv.kind != ConvKind::Dense {
            return None;
        }
        let along = |size: usize| (size + 2 * conv.pad).saturating_sub(conv.k) / conv.stride + 1;
        Some(Self {
            c_in: conv.src.c,
            c_out: conv.dst.c,
            k: conv.k,
            stride: conv.stride,
            pad: conv.pad,
            out_hw: (along(conv.in_hw.0), along(conv.in_hw.1)),
            residual: conv.residual.is_some(),
        })
    }

    /// Output pixels of one image.
    #[must_use]
    pub fn pixels(&self) -> usize {
        self.out_hw.0 * self.out_hw.1
    }
}

/// The distinct dense-convolution layer shapes of `program`, sorted: what a tune walks. A transposed
/// convolution is listed as the 1 x 1 convolution its tile is picked by: a tune times that product,
/// which is one of the two groups of each of its launches.
#[must_use]
pub fn layer_keys(program: &Program) -> BTreeSet<ConvKey> {
    program
        .steps
        .iter()
        .filter_map(|step| match step {
            Step::Conv(conv) => ConvKey::of(conv),
            Step::ConvT2(t) => ConvKey::of(&t.tile_conv()),
            _ => None,
        })
        .collect()
}

/// The distinct dense-convolution layer shapes of every program of a model served at several input
/// shapes, sorted: what a tune walks so the rectangles have rows of their own. A layer of the square
/// and of a rectangle share a row only when their output sides are the same.
#[must_use]
#[cfg(any(test, feature = "test-support"))]
pub fn layer_keys_of<'a>(programs: impl IntoIterator<Item = &'a Program>) -> BTreeSet<ConvKey> {
    programs.into_iter().flat_map(layer_keys).collect()
}

/// The batch sizes that share one measured tile: a table row is per layer shape and bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BatchBucket {
    /// One image.
    #[serde(rename = "1")]
    One,
    /// Two to eight images.
    #[serde(rename = "2-8")]
    Few,
    /// Nine images and more.
    #[serde(rename = "9+")]
    Many,
}

impl BatchBucket {
    /// Every bucket, smallest batch first.
    pub const ALL: [Self; 3] = [Self::One, Self::Few, Self::Many];

    /// The batch a row of this bucket is measured or written at: one row serves the whole bucket.
    #[must_use]
    pub const fn representative(self) -> usize {
        match self {
            Self::One => 1,
            Self::Few => 8,
            Self::Many => 16,
        }
    }

    /// The bucket `batch` images fall in (0 counts as 1).
    #[must_use]
    pub const fn of(batch: usize) -> Self {
        match batch {
            0 | 1 => Self::One,
            2..=8 => Self::Few,
            _ => Self::Many,
        }
    }
}

/// The batch from which the heuristic offers the 128-row tiles (unmeasured: plan 12 K1 owes the per-layer
/// times; a measured [`TuneTable`] entry overrides the rule). Below it every shape keeps the tile of the
/// 64-row family, which the models are close to TensorRT at.
const WIDE_FROM_BATCH: usize = 8;

/// CTAs a 128-row tile must put on the card to be offered: two waves of an 80-SM card (the RTX 3080 Ti;
/// the RTX A6000 has 84), so the last wave's idle share stays under a third.
const WIDE_TILE_CTAS: usize = 160;

/// The 128-row tile for `rows` rows of `c_out` channels, if the batch is one that offers them and the tile
/// puts [`WIDE_TILE_CTAS`] blocks on the card. The tile's width is the widest the channels fill (256, 128 or
/// 64): a narrower tile on wide channels would only be another small tile.
fn wide_tile(c_out: usize, rows: usize, batch: usize) -> Option<Tile> {
    if batch < WIDE_FROM_BATCH {
        return None;
    }
    let (bn, tile) = [
        (256, Tile::T128x256),
        (128, Tile::T128x128),
        (64, Tile::T128x64),
    ]
    .into_iter()
    .find(|(bn, _)| c_out >= *bn)?;
    (rows.div_ceil(128) * c_out.div_ceil(bn) >= WIDE_TILE_CTAS).then_some(tile)
}

/// The tile the heuristic picks for `key` served at `batch` images: a 128-row tile when the batch
/// offers one that fills the card, else [`narrow`]'s (a batch of 0 counts as 1).
#[must_use]
pub fn choose(key: &ConvKey, batch: usize) -> Tile {
    let rows = key.pixels() * batch.max(1);
    wide_tile(key.c_out, rows, batch).unwrap_or_else(|| narrow(key, batch))
}

/// The heuristic without the 128-row tiles: yolo.cu's rule on `M = batch * oh * ow`, the rows of
/// the implicit GEMM (a batch of 0 counts as 1).
#[must_use]
pub fn narrow(key: &ConvKey, batch: usize) -> Tile {
    let rows = key.pixels() * batch.max(1);
    let blocks64 = rows.div_ceil(64) * key.c_out.div_ceil(64);
    if key.k == 3 && rows >= 1600 && key.c_out >= 128 {
        Tile::T64x128
    } else if key.c_out <= 32 && rows >= 6400 {
        Tile::T64x32
    } else if blocks64 >= 24 {
        if key.k == 1 || rows > 400 {
            Tile::T64x64W8
        } else {
            Tile::T64x64W4
        }
    } else {
        Tile::T32x32
    }
}

/// One measured choice: the layer shape, the batch bucket it was measured for and the entry point of
/// the tile that won.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Measured {
    key: ConvKey,
    batch: BatchBucket,
    tile: String,
}

/// The card a table is written for: what [`TuneTable::check_card`] compares with the running one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableCard {
    /// The driver's device name.
    pub name: String,
    /// The compute capability, `major.minor`.
    pub compute_capability: String,
}

impl TableCard {
    /// The card `runtime` runs on, as a table names it. The writers of a table and its readers
    /// take it from here, because [`TuneTable::check_card`] compares the two to the byte.
    #[must_use]
    pub fn of(runtime: &NnRuntime) -> Self {
        let capability = runtime.gpu().compute_capability();
        Self {
            name: runtime.gpu().device().name().to_owned(),
            compute_capability: format!("{}.{}", capability.major, capability.minor),
        }
    }
}

impl fmt::Display for TableCard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (compute capability {})",
            self.name, self.compute_capability
        )
    }
}

/// The test arm that launches a squeeze-excite group as its three steps instead of the joined gate.
const GATE_APART: &str = "gate_apart";

/// Every test arm a table may carry.
const ARMS: [&str; 1] = [GATE_APART];

/// The file format [`TuneTable::to_json`] writes and [`TuneTable::from_json`] reads.
const FORMAT: u64 = 2;

/// The file form of a [`TuneTable`].
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TableFile {
    format: u64,
    card: TableCard,
    entries: Vec<Measured>,
    test_arms: Vec<String>,
}

/// Measured choices that override the heuristic, one per layer shape and batch bucket, kept sorted
/// so the same choices give the same file bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TuneTable {
    card: Option<TableCard>,
    chosen: BTreeMap<(ConvKey, BatchBucket), Measured>,
    arms: BTreeSet<&'static str>,
}

/// Why a tune file could not be read, written or used.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TuneFileError {
    /// The file could not be read.
    #[error("cannot read the tune table: {0}")]
    Read(String),
    /// The text is not a tune table.
    #[error("not a tune table: {0}")]
    Parse(String),
    /// The file is of another format (or of none: a bare list of rows).
    #[error("not a tune table of format {expected} (format: {found})", expected = FORMAT)]
    Format {
        /// The `format` the file holds.
        found: String,
    },
    /// An entry names a tile this build has no kernel for, or sits under another layer's key.
    #[error("entry for {key:?}: {reason}")]
    BadEntry {
        /// The entry's key.
        key: ConvKey,
        /// What is wrong.
        reason: String,
    },
    /// A test arm this build does not know.
    #[error("no test arm `{word}`")]
    UnknownArm {
        /// The word.
        word: String,
    },
    /// The table names no card.
    #[error("the tune table names no card")]
    NoCard,
    /// The table was written for another card.
    #[error("the tune table is of {table}, this card is {running}")]
    OtherCard {
        /// The card the table names.
        table: String,
        /// The running card.
        running: String,
    },
}

impl TuneTable {
    /// An empty table of no card: every layer takes the heuristic.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty table of `card`, to record into and write.
    #[must_use]
    pub fn for_card(card: TableCard) -> Self {
        Self {
            card: Some(card),
            ..Self::default()
        }
    }

    /// The card the table is of; `None` for a table made in memory with [`Self::new`].
    #[must_use]
    pub fn card(&self) -> Option<&TableCard> {
        self.card.as_ref()
    }

    /// Refuses a table that is not of `card`.
    ///
    /// # Errors
    ///
    /// [`TuneFileError::NoCard`] for a table that names none; [`TuneFileError::OtherCard`] for
    /// another name or compute capability.
    pub fn check_card(&self, card: &TableCard) -> Result<(), TuneFileError> {
        match &self.card {
            Some(own) if own == card => Ok(()),
            Some(own) => Err(TuneFileError::OtherCard {
                table: own.to_string(),
                running: card.to_string(),
            }),
            None => Err(TuneFileError::NoCard),
        }
    }

    /// Turns the test arm `word` on.
    ///
    /// # Errors
    ///
    /// [`TuneFileError::UnknownArm`] for a word that names no arm.
    pub fn add_arm(&mut self, word: &str) -> Result<(), TuneFileError> {
        let arm =
            ARMS.into_iter()
                .find(|arm| *arm == word)
                .ok_or_else(|| TuneFileError::UnknownArm {
                    word: word.to_owned(),
                })?;
        self.arms.insert(arm);
        Ok(())
    }

    /// The test arms the table turns on, in name order: none for a product file.
    pub fn arms(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.arms.iter().copied()
    }

    /// Records that `tile` measured fastest for `key` at the batches of `batch`. One row serves its
    /// whole bucket: every batch of the bucket takes this tile, whichever batch it was measured at.
    pub fn record(&mut self, key: ConvKey, batch: BatchBucket, tile: Tile) {
        self.chosen.insert(
            (key, batch),
            Measured {
                key,
                batch,
                tile: tile.entry().to_owned(),
            },
        );
    }

    /// The tile for `key` served at `batch` images: the one measured for the batch's bucket, else
    /// the heuristic's for that batch.
    #[must_use]
    pub fn tile(&self, key: &ConvKey, batch: usize) -> Tile {
        self.chosen
            .get(&(*key, BatchBucket::of(batch)))
            .and_then(|m| Tile::from_entry(&m.tile))
            .unwrap_or_else(|| choose(key, batch))
    }

    /// The measured row [`Self::tile`] reads for `key` at `batch` images, `None` where the
    /// heuristic decides.
    fn measured_row(&self, key: &ConvKey, batch: usize) -> Option<(ConvKey, BatchBucket)> {
        let row = (*key, BatchBucket::of(batch));
        self.chosen.contains_key(&row).then_some(row)
    }

    /// The keys of `keys` this table holds no measured choice for in `batch`'s bucket: the layers
    /// that still run on the heuristic, in key order (what a tune of a new input shape or batch has
    /// left to measure).
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn unmeasured<'a>(
        &self,
        keys: impl IntoIterator<Item = &'a ConvKey>,
        batch: BatchBucket,
    ) -> Vec<ConvKey> {
        let mut missing: Vec<ConvKey> = keys
            .into_iter()
            .filter(|k| !self.chosen.contains_key(&(**k, batch)))
            .copied()
            .collect();
        missing.sort_unstable();
        missing.dedup();
        missing
    }

    /// Measured entries held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.chosen.len()
    }

    /// Whether nothing was measured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chosen.is_empty()
    }

    /// The table as JSON text: one object of the format, the card, the rows sorted by key and the
    /// test arms.
    ///
    /// # Errors
    ///
    /// [`TuneFileError::NoCard`] for a table of no card; [`TuneFileError::Parse`] if serialisation
    /// fails (it does not for these types).
    pub fn to_json(&self) -> Result<String, TuneFileError> {
        let file = TableFile {
            format: FORMAT,
            card: self.card.clone().ok_or(TuneFileError::NoCard)?,
            entries: self.chosen.values().cloned().collect(),
            test_arms: self.arms.iter().map(|&arm| arm.to_owned()).collect(),
        };
        serde_json::to_string_pretty(&file).map_err(|e| TuneFileError::Parse(e.to_string()))
    }

    /// Reads a table written by [`Self::to_json`].
    ///
    /// # Errors
    ///
    /// [`TuneFileError`] for text that is not a table, another format, an unknown test arm or an
    /// entry naming a tile this build lacks or repeating a shape and bucket.
    pub fn from_json(text: &str) -> Result<Self, TuneFileError> {
        let parse = |e: serde_json::Error| TuneFileError::Parse(e.to_string());
        let value: serde_json::Value = serde_json::from_str(text).map_err(parse)?;
        let format = value.get("format");
        if format.and_then(serde_json::Value::as_u64) != Some(FORMAT) {
            return Err(TuneFileError::Format {
                found: format.map_or_else(|| "none".to_owned(), ToString::to_string),
            });
        }
        let file: TableFile = serde_json::from_value(value).map_err(parse)?;
        let mut table = Self::for_card(file.card);
        for word in &file.test_arms {
            table.add_arm(word)?;
        }
        for entry in file.entries {
            if Tile::from_entry(&entry.tile).is_none() {
                return Err(TuneFileError::BadEntry {
                    key: entry.key,
                    reason: format!("no tile `{}`", entry.tile),
                });
            }
            if table
                .chosen
                .insert((entry.key, entry.batch), entry.clone())
                .is_some()
            {
                return Err(TuneFileError::BadEntry {
                    key: entry.key,
                    reason: format!("the shape is listed twice for batch {:?}", entry.batch),
                });
            }
        }
        Ok(table)
    }

    /// [`Self::from_json`] of the file at `path`.
    ///
    /// # Errors
    ///
    /// [`TuneFileError::Read`] when the file cannot be read, else as [`Self::from_json`].
    pub fn read(path: &Path) -> Result<Self, TuneFileError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| TuneFileError::Read(format!("{}: {e}", path.display())))?;
        Self::from_json(&text)
    }
}

/// The tiles of a [`TuneTable`] as the device lowering takes them: a dense convolution's measured
/// tile or the heuristic's for the batch the program is lowered for.
#[derive(Debug, Clone, Copy)]
pub struct Tiles<'a>(pub &'a TuneTable);

impl TileChoice for Tiles<'_> {
    fn conv(&self, conv: &Conv, batch: usize) -> Tile {
        ConvKey::of(conv).map_or(Tile::T32x32, |key| self.0.tile(&key, batch))
    }

    fn joined_gate(&self) -> bool {
        !self.0.arms.contains(GATE_APART)
    }

    fn row(&self, conv: &Conv, batch: usize) -> Option<(ConvKey, BatchBucket)> {
        ConvKey::of(conv).and_then(|key| self.0.measured_row(&key, batch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(c_in: usize, c_out: usize, k: usize, hw: usize) -> ConvKey {
        ConvKey {
            c_in,
            c_out,
            k,
            stride: 1,
            pad: k / 2,
            out_hw: (hw, hw),
            residual: false,
        }
    }

    #[test]
    fn the_tuning_key_never_holds_a_batch_size() {
        let value = serde_json::to_value(key(64, 128, 3, 80)).expect("serialises");
        let mut names: Vec<&str> = value
            .as_object()
            .expect("an object")
            .keys()
            .map(String::as_str)
            .collect();
        names.sort_unstable();
        assert_eq!(
            names,
            ["c_in", "c_out", "k", "out_hw", "pad", "residual", "stride"]
        );
        assert!(names.iter().all(|n| !n.contains("batch")));
    }

    #[test]
    fn tiles_follow_the_layer_shape() {
        assert_eq!(choose(&key(64, 128, 3, 80), 1), Tile::T64x128);
        assert_eq!(choose(&key(16, 32, 1, 160), 1), Tile::T64x32);
        assert_eq!(choose(&key(128, 128, 1, 40), 1), Tile::T64x64W8);
        assert_eq!(choose(&key(256, 256, 3, 20), 1), Tile::T64x64W4);
        assert_eq!(choose(&key(256, 256, 3, 24), 1), Tile::T64x64W8);
        assert_eq!(choose(&key(64, 64, 1, 8), 1), Tile::T32x32);
    }

    /// ArcFace R50's layer3 (14 x 14, 256 channels, 53 % of its arithmetic) and layer4 (7 x 7, 512).
    #[test]
    fn a_small_map_leaves_the_smallest_tile_when_the_batch_fills_the_card() {
        let layer3 = key(256, 256, 3, 14);
        assert_eq!(choose(&layer3, 1), Tile::T32x32);
        assert_eq!(choose(&layer3, 32), Tile::T64x128);
        let layer4 = key(512, 512, 3, 7);
        assert_eq!(choose(&layer4, 1), Tile::T32x32);
        assert_ne!(choose(&layer4, 32), Tile::T32x32);
        // a 1 x 1 layer of 64 channels on 8 x 8: one block of rows at batch 1, 64 at batch 64.
        assert_eq!(choose(&key(64, 64, 1, 8), 1), Tile::T32x32);
        assert_eq!(choose(&key(64, 64, 1, 8), 64), Tile::T64x64W8);
    }

    #[test]
    fn a_batch_of_eight_or_more_whose_rows_fill_the_card_takes_a_128_row_tile() {
        // 80 x 80 maps of a batch of 32: 204,800 rows.
        assert_eq!(choose(&key(128, 128, 3, 80), 32), Tile::T128x128);
        assert_eq!(choose(&key(64, 64, 3, 80), 32), Tile::T128x64);
        // 40 x 40, 256 channels: 51,200 rows, 400 blocks of 128 x 256.
        assert_eq!(choose(&key(256, 256, 1, 40), 32), Tile::T128x256);
        // Too few blocks of that tile to fill two waves: the 64-row tile stays.
        assert_eq!(choose(&key(256, 256, 3, 14), 32), Tile::T64x128);
        // The same shapes at batch 1 and 2 keep the tiles they had.
        for batch in [1, 2, 7] {
            assert_eq!(choose(&key(128, 128, 3, 80), batch), Tile::T64x128);
            assert_eq!(choose(&key(64, 64, 3, 80), batch), Tile::T64x64W8);
        }
    }

    #[test]
    fn no_shape_takes_a_128_row_tile_below_the_batch_that_offers_them() {
        let wide = [Tile::T128x256, Tile::T128x128, Tile::T128x64];
        for c_out in [4, 32, 64, 80, 128, 256, 512] {
            for hw in [7, 14, 20, 40, 80, 160, 320] {
                for k in [1, 3] {
                    let layer = key(c_out, c_out, k, hw);
                    for batch in 0..WIDE_FROM_BATCH {
                        assert!(
                            !wide.contains(&choose(&layer, batch)),
                            "{layer:?} batch {batch}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn batch_one_and_zero_choose_what_the_per_image_rule_chose() {
        for (c_in, c_out, k, hw) in [(64, 128, 3, 80), (16, 32, 1, 160), (256, 256, 3, 20)] {
            let layer = key(c_in, c_out, k, hw);
            assert_eq!(choose(&layer, 0), choose(&layer, 1));
        }
    }

    #[test]
    fn the_buckets_are_one_two_to_eight_and_nine_up() {
        let of = BatchBucket::of;
        assert_eq!(
            [of(0), of(1), of(2), of(8), of(9), of(32)],
            [
                BatchBucket::One,
                BatchBucket::One,
                BatchBucket::Few,
                BatchBucket::Few,
                BatchBucket::Many,
                BatchBucket::Many
            ]
        );
    }

    #[test]
    fn a_measured_choice_overrides_the_heuristic_for_its_bucket_only_and_round_trips() {
        let k = key(256, 256, 3, 14);
        let mut table = TuneTable::for_card(card());
        assert_eq!(table.tile(&k, 32), Tile::T64x128);
        table.record(k, BatchBucket::Many, Tile::T64x64W8);
        assert_eq!(table.tile(&k, 32), Tile::T64x64W8);
        assert_eq!(table.tile(&k, 9), Tile::T64x64W8);
        assert_eq!(table.tile(&k, 8), choose(&k, 8));
        assert_eq!(table.tile(&k, 1), Tile::T32x32);
        assert_eq!(table.unmeasured([&k], BatchBucket::Many), Vec::new());
        assert_eq!(table.unmeasured([&k], BatchBucket::One), vec![k]);
        let text = table.to_json().expect("json");
        assert!(text.contains("\"9+\""), "{text}");
        assert_eq!(TuneTable::from_json(&text).expect("reads"), table);
    }

    fn card() -> TableCard {
        TableCard {
            name: "NVIDIA RTX A6000".to_owned(),
            compute_capability: "8.6".to_owned(),
        }
    }

    #[test]
    fn a_tile_this_build_lacks_and_a_repeated_shape_are_refused() {
        let mut table = TuneTable::for_card(card());
        table.record(key(64, 128, 3, 80), BatchBucket::One, Tile::T32x32);
        let text = table.to_json().expect("json");
        let renamed = text.replace("convmma_f16_t32x32", "convmma_f16_t96x96");
        assert!(matches!(
            TuneTable::from_json(&renamed),
            Err(TuneFileError::BadEntry { .. })
        ));
        let mut twice: serde_json::Value = serde_json::from_str(&text).expect("an object");
        let rows = twice["entries"].as_array_mut().expect("rows");
        let again = rows[0].clone();
        rows.push(again);
        assert!(matches!(
            TuneTable::from_json(&twice.to_string()),
            Err(TuneFileError::BadEntry { .. })
        ));
    }

    #[test]
    fn a_table_keeps_its_card_and_arms_through_the_file() {
        let mut table = TuneTable::for_card(card());
        table.record(key(64, 128, 3, 80), BatchBucket::Few, Tile::T128x64);
        table.add_arm("gate_apart").expect("a known arm");
        let text = table.to_json().expect("json");
        let value: serde_json::Value = serde_json::from_str(&text).expect("an object");
        assert_eq!(value["format"], 2);
        assert_eq!(value["card"]["name"], "NVIDIA RTX A6000");
        assert_eq!(value["card"]["compute_capability"], "8.6");
        assert_eq!(value["entries"][0]["batch"], "2-8");
        assert_eq!(value["test_arms"], serde_json::json!(["gate_apart"]));
        let read = TuneTable::from_json(&text).expect("reads");
        assert_eq!(read, table);
        assert_eq!(read.card(), Some(&card()));
        assert!(!Tiles(&read).joined_gate());
        assert!(Tiles(&TuneTable::for_card(card())).joined_gate());
    }

    #[test]
    fn a_bare_list_another_format_and_an_unknown_arm_are_refused() {
        for bare in ["[]", r#"[{"batch": "1"}]"#] {
            assert!(
                matches!(
                    TuneTable::from_json(bare),
                    Err(TuneFileError::Format { .. })
                ),
                "{bare}"
            );
        }
        let text = TuneTable::for_card(card()).to_json().expect("json");
        let other = text.replace("\"format\": 2", "\"format\": 3");
        assert!(matches!(
            TuneTable::from_json(&other),
            Err(TuneFileError::Format { .. })
        ));
        let armed = text.replace("\"test_arms\": []", "\"test_arms\": [\"gate_gone\"]");
        assert!(matches!(
            TuneTable::from_json(&armed),
            Err(TuneFileError::UnknownArm { .. })
        ));
        assert!(matches!(
            TuneTable::new().add_arm("gate_gone"),
            Err(TuneFileError::UnknownArm { .. })
        ));
    }

    #[test]
    fn a_table_of_another_card_or_of_none_is_refused() {
        let table = TuneTable::for_card(card());
        table.check_card(&card()).expect("its own card");
        let other_name = TableCard {
            name: "NVIDIA GeForce RTX 3080 Ti".to_owned(),
            ..card()
        };
        let other_capability = TableCard {
            compute_capability: "8.0".to_owned(),
            ..card()
        };
        for running in [other_name, other_capability] {
            assert!(matches!(
                table.check_card(&running),
                Err(TuneFileError::OtherCard { .. })
            ));
        }
        assert!(matches!(
            TuneTable::new().check_card(&card()),
            Err(TuneFileError::NoCard)
        ));
        assert!(matches!(
            TuneTable::new().to_json(),
            Err(TuneFileError::NoCard)
        ));
    }

    #[test]
    fn the_narrow_rule_keeps_the_64_row_tile_where_the_wide_rule_takes_over() {
        for (layer, want) in [
            (key(128, 128, 3, 80), Tile::T64x128),
            (key(64, 64, 3, 80), Tile::T64x64W8),
            (key(256, 256, 1, 40), Tile::T64x64W8),
        ] {
            assert_eq!(choose(&layer, 32).bm(), 128, "{layer:?}");
            assert_eq!(narrow(&layer, 32), want, "{layer:?}");
        }
        for c_out in [4, 32, 64, 80, 128, 256, 512] {
            for hw in [7, 14, 20, 40, 80, 160, 320] {
                for k in [1, 3] {
                    let layer = key(c_out, c_out, k, hw);
                    for batch in 0..WIDE_FROM_BATCH {
                        assert_eq!(
                            narrow(&layer, batch),
                            choose(&layer, batch),
                            "{layer:?} batch {batch}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_buckets_representative_batch_is_in_the_bucket() {
        assert_eq!(
            BatchBucket::ALL.map(BatchBucket::representative),
            [1, 8, 16]
        );
        for bucket in BatchBucket::ALL {
            assert_eq!(BatchBucket::of(bucket.representative()), bucket);
        }
    }
}
