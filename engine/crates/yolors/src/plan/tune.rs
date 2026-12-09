//! Tile choice of the FP16 convolution (K1), per layer shape.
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

use std::collections::BTreeMap;

use gpu_nn::net::{Conv, ConvKind};
use serde::{Deserialize, Serialize};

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

/// A block tile of the K1 kernel: the entry point it launches and its geometry. Every tile walks
/// `K` in steps of 32 through a three-stage `cp.async` pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Tile {
    /// 64 x 128, a 2 x 4 warp grid.
    T64x128,
    /// 64 x 64, a 2 x 4 warp grid.
    T64x64W8,
    /// 64 x 64, a 2 x 2 warp grid.
    T64x64W4,
    /// 64 x 32, a 2 x 2 warp grid.
    T64x32,
    /// 32 x 32, a 2 x 2 warp grid.
    T32x32,
}

impl Tile {
    /// Every candidate, the set a measured tune tries per layer.
    pub const ALL: [Self; 5] = [
        Self::T64x128,
        Self::T64x64W8,
        Self::T64x64W4,
        Self::T64x32,
        Self::T32x32,
    ];

    /// Output pixels per block.
    #[must_use]
    pub const fn bm(self) -> usize {
        match self {
            Self::T64x128 | Self::T64x64W8 | Self::T64x64W4 | Self::T64x32 => 64,
            Self::T32x32 => 32,
        }
    }

    /// Output channels per block.
    #[must_use]
    pub const fn bn(self) -> usize {
        match self {
            Self::T64x128 => 128,
            Self::T64x64W8 | Self::T64x64W4 => 64,
            Self::T64x32 | Self::T32x32 => 32,
        }
    }

    /// Threads per block: the warp grid times 32.
    #[must_use]
    pub const fn threads(self) -> usize {
        match self {
            Self::T64x128 | Self::T64x64W8 => 8 * 32,
            Self::T64x64W4 | Self::T64x32 | Self::T32x32 => 4 * 32,
        }
    }

    /// The entry point of the `convmma` kernel area this tile launches.
    #[must_use]
    pub const fn entry(self) -> &'static str {
        match self {
            Self::T64x128 => "convmma_f16_t64x128",
            Self::T64x64W8 => "convmma_f16_t64x64w8",
            Self::T64x64W4 => "convmma_f16_t64x64w4",
            Self::T64x32 => "convmma_f16_t64x32",
            Self::T32x32 => "convmma_f16_t32x32",
        }
    }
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

/// Measured choices that override the heuristic, one per layer shape, kept as a sorted list so
/// the same choices give the same file bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuneTable {
    chosen: BTreeMap<String, Tile>,
    keys: BTreeMap<String, ConvKey>,
}

/// Why a tune file could not be read.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TuneFileError {
    /// The text is not a tune table.
    #[error("not a tune table: {0}")]
    Parse(String),
    /// An entry's key holds a batch size or does not match its tile slot.
    #[error("entry `{0}` is not keyed by its layer shape")]
    BadKey(String),
}

impl TuneTable {
    /// An empty table: every layer takes the heuristic.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records that `tile` measured fastest for `key`.
    pub fn record(&mut self, key: ConvKey, tile: Tile) {
        let name = Self::name(&key);
        self.chosen.insert(name.clone(), tile);
        self.keys.insert(name, key);
    }

    /// The tile for `key`: the measured one, else the heuristic's.
    #[must_use]
    pub fn tile(&self, key: &ConvKey) -> Tile {
        self.chosen
            .get(&Self::name(key))
            .copied()
            .unwrap_or_else(|| choose(key))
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

    /// The table as JSON text.
    ///
    /// # Errors
    ///
    /// [`TuneFileError::Parse`] if serialisation fails (it does not for these types).
    pub fn to_json(&self) -> Result<String, TuneFileError> {
        serde_json::to_string_pretty(self).map_err(|e| TuneFileError::Parse(e.to_string()))
    }

    /// Reads a table written by [`Self::to_json`].
    ///
    /// # Errors
    ///
    /// [`TuneFileError`] for text that is not a table, or an entry whose name is not its key's.
    pub fn from_json(text: &str) -> Result<Self, TuneFileError> {
        let table: Self =
            serde_json::from_str(text).map_err(|e| TuneFileError::Parse(e.to_string()))?;
        for (name, key) in &table.keys {
            if *name != Self::name(key) || !table.chosen.contains_key(name) {
                return Err(TuneFileError::BadKey(name.clone()));
            }
        }
        if table.chosen.len() != table.keys.len() {
            return Err(TuneFileError::Parse("tiles and keys differ".into()));
        }
        Ok(table)
    }

    fn name(key: &ConvKey) -> String {
        format!(
            "ci{}-co{}-k{}-s{}-p{}-{}x{}-r{}",
            key.c_in,
            key.c_out,
            key.k,
            key.stride,
            key.pad,
            key.out_hw.0,
            key.out_hw.1,
            u8::from(key.residual)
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
    fn an_entry_under_another_key_is_refused() {
        let mut table = TuneTable::new();
        table.record(key(64, 128, 3, 80), Tile::T32x32);
        let text = table
            .to_json()
            .expect("json")
            .replace("ci64-co128", "ci64-co129");
        assert!(matches!(
            TuneTable::from_json(&text),
            Err(TuneFileError::BadKey(_) | TuneFileError::Parse(_))
        ));
    }

    #[test]
    fn every_tile_names_an_entry_and_a_geometry() {
        for tile in Tile::ALL {
            assert!(tile.entry().starts_with("convmma_f16_t"));
            assert_eq!((tile.bm() % 16, tile.bn() % 16), (0, 0));
            assert_eq!(tile.threads() % 32, 0);
        }
    }
}
