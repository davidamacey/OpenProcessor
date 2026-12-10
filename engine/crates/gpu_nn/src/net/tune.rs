//! Tile choice of the FP16 convolution (K1), per layer shape, for every family that runs on the
//! tensor cores (shared by `yolors` and `faces_rs`).
//!
//! A convolution layer runs as an implicit GEMM `C[M, N] = A[M, K] * B[N, K]^T` with `M` the
//! output pixels, `N` the output channels and `K = k * k * channels`. The block tile (`BM x BN`)
//! and its warp grid change only how the work is cut up, never the order in which one output
//! element's products are summed (the `K` axis is walked in steps of 16 whatever the tile), so
//! the choice cannot change an output bit and batch invariance (BI-1) does not depend on it.
//!
//! The tuning key is the **layer shape of one image**: it never holds the batch size. A model
//! served at batch 1, 8 and 64 picks each layer's tile once and keeps it, so a persisted table
//! (measured on a card, owed to the wave run) is valid for every batch the session is built
//! for. yolo.cu's own heuristic reads `M = batch * oh * ow`; the thresholds here are the same
//! numbers applied to the per-image `oh * ow`, which is the deviation the key rule forces.
//!
//! Sources: yolo.cu `engine/engine.cu` (MIT, `runOp`, the `LAUNCH_TILE` choice and `wide`
//! rule); the measured rejections of the card's phase-2 preamble (64x256 tiles, `cp.async.ca`,
//! two-pass im2col) are not offered as candidates.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::cuda::TileChoice;
use super::{Conv, ConvKind, Program, Step};
use crate::kernels::convmma::Tile;
use crate::shape::AttnShape;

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

/// The distinct dense-convolution layer shapes of `program`, sorted: what a tune walks.
#[must_use]
pub fn layer_keys(program: &Program) -> BTreeSet<ConvKey> {
    program
        .steps
        .iter()
        .filter_map(|step| match step {
            Step::Conv(conv) => ConvKey::of(conv),
            _ => None,
        })
        .collect()
}

/// The distinct dense-convolution layer shapes of every program of a model served at several input
/// shapes, sorted: what a tune walks so the rectangles have rows of their own. A layer of the square
/// and of a rectangle share a row only when their output sides are the same.
#[must_use]
pub fn layer_keys_of<'a>(programs: impl IntoIterator<Item = &'a Program>) -> BTreeSet<ConvKey> {
    programs.into_iter().flat_map(layer_keys).collect()
}

/// The tile the heuristic picks for `key`: yolo.cu's rule on the per-image output size.
#[must_use]
pub fn choose(key: &ConvKey) -> Tile {
    let pixels = key.pixels();
    let blocks64 = pixels.div_ceil(64) * key.c_out.div_ceil(64);
    if key.k == 3 && pixels >= 1600 && key.c_out >= 128 {
        Tile::T64x128
    } else if key.c_out <= 32 && pixels >= 6400 {
        Tile::T64x32
    } else if blocks64 >= 24 {
        if key.k == 1 || pixels > 400 {
            Tile::T64x64W8
        } else {
            Tile::T64x64W4
        }
    } else {
        Tile::T32x32
    }
}

/// One measured choice: the layer shape and the entry point of the tile that won.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Measured {
    key: ConvKey,
    tile: String,
}

/// Measured choices that override the heuristic, one per layer shape, kept sorted by shape so the
/// same choices give the same file bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TuneTable {
    chosen: BTreeMap<ConvKey, Measured>,
}

/// Why a tune file could not be read.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TuneFileError {
    /// The text is not a tune table.
    #[error("not a tune table: {0}")]
    Parse(String),
    /// An entry names a tile this build has no kernel for, or sits under another layer's key.
    #[error("entry for {key:?}: {reason}")]
    BadEntry {
        /// The entry's key.
        key: ConvKey,
        /// What is wrong.
        reason: String,
    },
}

impl TuneTable {
    /// An empty table: every layer takes the heuristic.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records that `tile` measured fastest for `key`.
    pub fn record(&mut self, key: ConvKey, tile: Tile) {
        self.chosen.insert(
            key,
            Measured {
                key,
                tile: tile.entry().to_owned(),
            },
        );
    }

    /// The tile for `key`: the measured one, else the heuristic's.
    #[must_use]
    pub fn tile(&self, key: &ConvKey) -> Tile {
        self.chosen
            .get(key)
            .and_then(|m| Tile::from_entry(&m.tile))
            .unwrap_or_else(|| choose(key))
    }

    /// The keys of `keys` this table holds no measured choice for: the layers that still run on the
    /// heuristic, in key order (what a tune of a new input shape has left to measure).
    #[must_use]
    pub fn unmeasured<'a>(&self, keys: impl IntoIterator<Item = &'a ConvKey>) -> Vec<ConvKey> {
        let mut missing: Vec<ConvKey> = keys
            .into_iter()
            .filter(|k| !self.chosen.contains_key(k))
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

    /// The table as JSON text: a list of `{key, tile}` sorted by key.
    ///
    /// # Errors
    ///
    /// [`TuneFileError::Parse`] if serialisation fails (it does not for these types).
    pub fn to_json(&self) -> Result<String, TuneFileError> {
        let list: Vec<&Measured> = self.chosen.values().collect();
        serde_json::to_string_pretty(&list).map_err(|e| TuneFileError::Parse(e.to_string()))
    }

    /// Reads a table written by [`Self::to_json`].
    ///
    /// # Errors
    ///
    /// [`TuneFileError`] for text that is not a table or an entry naming a tile this build lacks.
    pub fn from_json(text: &str) -> Result<Self, TuneFileError> {
        let list: Vec<Measured> =
            serde_json::from_str(text).map_err(|e| TuneFileError::Parse(e.to_string()))?;
        let mut chosen = BTreeMap::new();
        for entry in list {
            if Tile::from_entry(&entry.tile).is_none() {
                return Err(TuneFileError::BadEntry {
                    key: entry.key,
                    reason: format!("no tile `{}`", entry.tile),
                });
            }
            if chosen.insert(entry.key, entry.clone()).is_some() {
                return Err(TuneFileError::BadEntry {
                    key: entry.key,
                    reason: "the shape is listed twice".to_owned(),
                });
            }
        }
        Ok(Self { chosen })
    }
}

/// The tiles of a [`TuneTable`] as the device lowering takes them: a dense convolution's measured
/// tile or the heuristic's, and the two products of the two-product attention by the same rule on
/// their shapes (the scores are a `tokens x tokens` product over `key_dim`, the context a
/// `tokens x head_dim` product over `tokens`, both one image's).
#[derive(Debug, Clone, Copy)]
pub struct Tiles<'a>(pub &'a TuneTable);

impl TileChoice for Tiles<'_> {
    fn conv(&self, conv: &Conv) -> Tile {
        ConvKey::of(conv).map_or(Tile::T32x32, |key| self.0.tile(&key))
    }

    fn attention(&self, shape: &AttnShape) -> (Tile, Tile) {
        let product = |c_in, c_out| ConvKey {
            c_in,
            c_out,
            k: 1,
            stride: 1,
            pad: 0,
            out_hw: (shape.tokens, 1),
            residual: false,
        };
        (
            self.0.tile(&product(shape.key_dim, shape.tokens)),
            self.0.tile(&product(shape.tokens, shape.head_dim)),
        )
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
    fn the_attention_products_take_tiles_by_their_own_shapes() {
        let shape = AttnShape {
            batch: 1,
            tokens: 400,
            heads: 1,
            key_dim: 16,
            head_dim: 32,
            scale: 1.0,
        };
        let table = TuneTable::new();
        let (scores, context) = Tiles(&table).attention(&shape);
        // 400 x 400 over 16 channels; 400 x 32 over 400.
        let product = |c_in, c_out| ConvKey {
            c_in,
            c_out,
            k: 1,
            stride: 1,
            pad: 0,
            out_hw: (400, 1),
            residual: false,
        };
        assert_eq!(scores, choose(&product(16, 400)));
        assert_eq!(context, choose(&product(400, 32)));
        assert_eq!((scores, context), (Tile::T64x64W8, Tile::T32x32));
    }

    #[test]
    fn tiles_follow_the_layer_shape() {
        assert_eq!(choose(&key(64, 128, 3, 80)), Tile::T64x128);
        assert_eq!(choose(&key(16, 32, 1, 160)), Tile::T64x32);
        assert_eq!(choose(&key(128, 128, 1, 40)), Tile::T64x64W8);
        assert_eq!(choose(&key(256, 256, 3, 20)), Tile::T64x64W4);
        assert_eq!(choose(&key(256, 256, 3, 24)), Tile::T64x64W8);
        assert_eq!(choose(&key(64, 64, 1, 8)), Tile::T32x32);
    }

    #[test]
    fn a_measured_choice_overrides_the_heuristic_and_round_trips() {
        let k = key(64, 128, 3, 80);
        let mut table = TuneTable::new();
        assert_eq!(table.tile(&k), Tile::T64x128);
        table.record(k, Tile::T64x64W8);
        assert_eq!(table.tile(&k), Tile::T64x64W8);
        let text = table.to_json().expect("json");
        assert_eq!(TuneTable::from_json(&text).expect("reads"), table);
        assert!(!text.contains("batch"));
    }

    #[test]
    fn a_tile_this_build_lacks_and_a_repeated_shape_are_refused() {
        let mut table = TuneTable::new();
        table.record(key(64, 128, 3, 80), Tile::T32x32);
        let text = table.to_json().expect("json");
        let renamed = text.replace("convmma_f16_t32x32", "convmma_f16_t96x96");
        assert!(matches!(
            TuneTable::from_json(&renamed),
            Err(TuneFileError::BadEntry { .. })
        ));
        let twice = format!(
            "[{0}, {0}]",
            text.trim().trim_start_matches('[').trim_end_matches(']')
        );
        assert!(matches!(
            TuneTable::from_json(&twice),
            Err(TuneFileError::BadEntry { .. })
        ));
    }
}
