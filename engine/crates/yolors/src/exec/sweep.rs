//! `yolors sweep`: the tile table of a model, measured on a card.
//!
//! Every distinct dense-convolution layer shape ([`ConvKey`]) is measured at the representative
//! batch of every [`BatchBucket`]. The layer becomes a program of that one convolution, loaded once
//! per [`Tile`] as an FP16 session whose lowering takes that tile; its captured graph is replayed
//! and timed with the events of `yolors bench` ([`PrecisionSessions::time_replay`]). The tiles are
//! timed in two turns, so a drift of the card shows as spread, and a tile replaces the rule's
//! ([`choose`]) only when it is faster beyond that spread. A row of the table serves its whole
//! bucket, so for the bucket of 2 to 8 the picked tile is also timed at batches 2 and 4 against the
//! rule's tile there.
//!
//! The timings are printed; only the tiles are written to the file.

use std::collections::BTreeMap;
use std::path::Path;

use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::{Model, PrecisionError, PrecisionSessions, TileChoice};
use gpu_nn::net::tune::{BatchBucket, ConvKey, TuneFileError, TuneTable, choose, layer_keys};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, Program, ProgramInput, Step, View, WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;
use gpu_runtime::ModelId;
use serde::Serialize;

use super::bench::{BenchError, OpenCard, StatsError, sample, summarize};
use crate::SpecError;
use crate::arch::{Spec, lower};
use crate::manifest::Manifest;

/// The batches inside the bucket of 2 to 8 that its row, measured at 8, also decides.
const BELOW_FEW: [usize; 2] = [2, 4];

/// What to sweep.
#[derive(Debug, Clone, Copy)]
pub struct SweepRequest<'a> {
    /// The model folder.
    pub model: &'a Path,
    /// The table file written when every layer is measured.
    pub out: &'a Path,
    /// A table of this card to add to: its rows of other shapes are kept.
    pub merge: Option<&'a Path>,
    /// Discarded replays before the timed ones.
    pub warmup: usize,
    /// Timed replays of one turn.
    pub samples: usize,
    /// The card's ordinal (`CUDA_DEVICE_ORDER=PCI_BUS_ID` numbering).
    pub device: u32,
}

/// One line of output: one layer shape at one bucket's representative batch.
#[derive(Debug, Clone, Serialize)]
pub struct SweepRow {
    /// The layer shape.
    pub key: ConvKey,
    /// The batch measured.
    pub batch: usize,
    /// The entry of the tile written to the table.
    pub picked: &'static str,
    /// The entry of the rule's tile.
    pub rule: &'static str,
    /// The two median replay times of each tile, ms.
    pub ms: BTreeMap<&'static str, [f32; 2]>,
    /// The batches below the measured one at which the rule's tile is faster than the picked one
    /// beyond the spread.
    pub rule_faster_at: Vec<usize>,
}

/// Why a sweep could not finish. Nothing is written then.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SweepError {
    /// The manifest or architecture was refused.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// The card could not be opened, or no timed replay was asked.
    #[error(transparent)]
    Bench(#[from] BenchError),
    /// A timing was unusable.
    #[error(transparent)]
    Stats(#[from] StatsError),
    /// The layer has no FP16 form, or its session could not be loaded or replayed.
    #[error("layer {key:?}: {source}")]
    Session {
        /// The layer.
        key: ConvKey,
        /// Why (boxed: the key beside it would make every result large).
        source: Box<PrecisionError>,
    },
    /// The `--merge` table was refused, or the table could not be made into a file.
    #[error(transparent)]
    Table(#[from] TuneFileError),
    /// The table file could not be written.
    #[error("cannot write the table: {0}")]
    Write(#[from] std::io::Error),
}

/// Every convolution takes the one tile.
struct Fixed(Tile);

impl TileChoice for Fixed {
    fn conv(&self, _: &Conv, _: usize) -> Tile {
        self.0
    }
}

/// The program of one dense convolution of `key`: its input, its output, the residual it adds, and
/// an answer of one pixel that nothing writes. An answer the convolution wrote would end in a cast
/// to FP32 inside the timed graph; this way the graph holds the convolution's launch alone.
fn one_conv(key: &ConvKey) -> Program {
    // The largest input side that gives the output side: the even side of a stride 2 layer.
    let side = |out: usize| {
        (out.saturating_sub(1) * key.stride + key.k + key.stride.saturating_sub(1))
            .saturating_sub(2 * key.pad)
    };
    let in_hw = (side(key.out_hw.0), side(key.out_hw.1));
    let view = |buf, c| View {
        buf: BufferId(buf),
        c_off: 0,
        c,
        row_off: 0,
    };
    let out = BufferDesc {
        rows: key.pixels(),
        c: key.c_out,
    };
    let mut buffers = vec![
        BufferDesc {
            rows: in_hw.0 * in_hw.1,
            c: key.c_in,
        },
        out,
        BufferDesc { rows: 1, c: 8 },
    ];
    let residual = key.residual.then(|| {
        buffers.push(out);
        view(3, key.c_out)
    });
    Program {
        buffers,
        weights: vec![
            WeightDesc {
                len: key.c_out * key.k * key.k * key.c_in,
            },
            WeightDesc { len: key.c_out },
        ],
        steps: vec![Step::Conv(Conv {
            kind: ConvKind::Dense,
            src: view(0, key.c_in),
            dst: view(1, key.c_out),
            residual,
            weight: WeightId(0),
            bias: WeightId(1),
            wc: key.c_in,
            k: key.k,
            stride: key.stride,
            pad: key.pad,
            act: Activation::Silu,
            in_hw,
        })],
        // Nothing reads the planes: there is no first layer.
        input: ProgramInput::Planes { hw: (1, 1) },
        output: BufferId(2),
    }
}

/// The two median replay times of one tile.
#[derive(Debug, Clone, Copy)]
struct Timed {
    tile: Tile,
    medians: [f32; 2],
}

impl Timed {
    fn ms(self) -> f32 {
        (self.medians[0] + self.medians[1]) / 2.0
    }

    fn spread(self) -> f32 {
        (self.medians[0] - self.medians[1]).abs()
    }

    /// Faster than `other` by more than the spread of either's two repeats.
    fn beats(self, other: Self) -> bool {
        other.ms() - self.ms() > self.spread().max(other.spread())
    }
}

/// The tile to write: the fastest, unless it is inside the spread of the rule's.
fn pick(timed: &[Timed], rule: Tile) -> Tile {
    let Some(&ruled) = timed.iter().find(|t| t.tile == rule) else {
        return rule;
    };
    timed
        .iter()
        .copied()
        .min_by(|a, b| a.ms().total_cmp(&b.ms()))
        .filter(|best| best.beats(ruled))
        .map_or(rule, |best| best.tile)
}

fn layer_error(key: ConvKey, source: PrecisionError) -> SweepError {
    SweepError::Session {
        key,
        source: Box::new(source),
    }
}

/// The layer whose sessions are timed: its key and one session per tile.
struct Layer {
    key: ConvKey,
    sessions: Vec<(Tile, PrecisionSessions)>,
}

impl Layer {
    /// One FP16 session per tile for batches of up to `max_batch` images.
    fn load(card: &OpenCard, key: ConvKey, max_batch: usize) -> Result<Self, SweepError> {
        let program = one_conv(&key);
        let owner = ModelId::new("sweep");
        let sessions = Tile::ALL
            .into_iter()
            .map(|tile| {
                // The values do not change the time of a tensor-core product.
                let model = Model {
                    program: &program,
                    labels: vec!["weight", "bias"],
                    weights: program.weights.iter().map(|w| vec![0.0; w.len]).collect(),
                };
                PrecisionSessions::load(
                    &card.runtime,
                    (&card.store, &owner),
                    model,
                    (max_batch, true, &Fixed(tile)),
                )
                .map(|session| (tile, session))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|source| layer_error(key, source))?;
        Ok(Self { key, sessions })
    }

    /// The median replay at `batch` of each tile of `wanted`, ms.
    fn turn(
        &mut self,
        wanted: &[Tile],
        batch: usize,
        (warmup, samples): (usize, usize),
    ) -> Result<Vec<(Tile, f32)>, SweepError> {
        let key = self.key;
        self.sessions
            .iter_mut()
            .filter(|(tile, _)| wanted.contains(tile))
            .map(|(tile, session)| -> Result<(Tile, f32), SweepError> {
                let times = sample(warmup, samples, || session.time_replay(batch))
                    .map_err(|source| layer_error(key, source))?;
                Ok((*tile, summarize(&times)?.median))
            })
            .collect()
    }

    /// Each tile of `wanted` timed twice at `batch`, all of them once and then all of them again.
    fn timed(
        &mut self,
        wanted: &[Tile],
        batch: usize,
        runs: (usize, usize),
    ) -> Result<Vec<Timed>, SweepError> {
        let first = self.turn(wanted, batch, runs)?;
        let second = self.turn(wanted, batch, runs)?;
        Ok(first
            .into_iter()
            .zip(second)
            .map(|(first, second)| Timed {
                tile: first.0,
                medians: [first.1, second.1],
            })
            .collect())
    }
}

/// Measures `key` for `bucket`: the tile to write and the row to print.
fn measure(
    card: &OpenCard,
    key: ConvKey,
    bucket: BatchBucket,
    runs: (usize, usize),
) -> Result<(Tile, SweepRow), SweepError> {
    let batch = bucket.representative();
    let mut layer = Layer::load(card, key, batch)?;
    let timed = layer.timed(&Tile::ALL, batch, runs)?;
    let rule = choose(&key, batch);
    let picked = pick(&timed, rule);
    let mut rule_faster_at = Vec::new();
    if bucket == BatchBucket::Few {
        for below in BELOW_FEW {
            let there = choose(&key, below);
            if there == picked {
                continue;
            }
            let pair = layer.timed(&[picked, there], below, runs)?;
            let of = |tile: Tile| pair.iter().copied().find(|t| t.tile == tile);
            if let (Some(ours), Some(ruled)) = (of(picked), of(there))
                && ruled.beats(ours)
            {
                rule_faster_at.push(below);
            }
        }
    }
    let row = SweepRow {
        key,
        batch,
        picked: picked.entry(),
        rule: rule.entry(),
        ms: timed.iter().map(|t| (t.tile.entry(), t.medians)).collect(),
        rule_faster_at,
    };
    Ok((picked, row))
}

/// Measures every dense-convolution layer shape of the model at every batch bucket, calling `emit`
/// with each row, and writes the table of the picked tiles.
///
/// # Errors
///
/// [`SweepError`] for no timed replay, a refused model or `--merge` table (unreadable or of another
/// card), a card that cannot be opened, a kernel area that is not built into the binary, a card
/// below compute capability 8.0, a layer with no FP16 form, a failed replay or an unwritable file.
pub fn run(request: &SweepRequest<'_>, mut emit: impl FnMut(&SweepRow)) -> Result<(), SweepError> {
    if request.samples == 0 {
        return Err(BenchError::NoSamples.into());
    }
    let merged = request.merge.map(TuneTable::read).transpose()?;
    let manifest = Manifest::read(request.model)?;
    let spec = Spec::from_manifest(&manifest)?;
    let lowered = lower(&spec, manifest.input_hw()?)?;
    let card = OpenCard::open(request.device)?;
    let mut table = match merged {
        Some(table) => {
            table.check_card(&card.table_card())?;
            table
        }
        None => TuneTable::for_card(card.table_card()),
    };
    for key in layer_keys(&lowered.program) {
        for bucket in BatchBucket::ALL {
            let (tile, row) = measure(&card, key, bucket, (request.warmup, request.samples))?;
            table.record(key, bucket, tile);
            emit(&row);
        }
    }
    std::fs::write(request.out, table.to_json()?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu_nn::net::cuda::{Op, launches_fp16};
    use gpu_nn::net::fp16::Fp16Program;
    use gpu_nn::net::session::arena_fp16;

    fn key(c_in: usize, c_out: usize, k: usize, stride: usize, residual: bool) -> ConvKey {
        ConvKey {
            c_in,
            c_out,
            k,
            stride,
            pad: k / 2,
            out_hw: (7, 10),
            residual,
        }
    }

    #[test]
    fn the_program_of_a_layer_shape_is_that_layers_one_launch() {
        for want in [
            key(16, 32, 1, 1, false),
            key(64, 128, 3, 2, false),
            key(128, 128, 3, 1, true),
        ] {
            let program = one_conv(&want);
            let [Step::Conv(conv)] = program.steps.as_slice() else {
                panic!("one convolution");
            };
            assert_eq!(ConvKey::of(conv), Some(want));
            let fp = Fp16Program::new(&program).expect("an FP16 form");
            let arena = arena_fp16(&fp, 8).expect("a plan");
            let plan = launches_fp16(&fp, &arena, 8, &Fixed(Tile::T128x64)).expect("lowers");
            assert!(!plan.flags, "no cast, so no overflow word");
            let [Op::ConvMma(op)] = plan.ops.as_slice() else {
                panic!("{:?}", plan.ops);
            };
            assert_eq!(op.tile, Tile::T128x64);
            assert_eq!(op.residual.is_some(), want.residual);
        }
    }

    #[test]
    fn a_tile_replaces_the_rules_only_beyond_the_spread_of_two_repeats() {
        let timed = |tile, a, b| Timed {
            tile,
            medians: [a, b],
        };
        let rule = timed(Tile::T64x128, 1.0, 1.2);
        // Faster by 0.1 ms with a spread of 0.2 ms: a tie.
        let near = [rule, timed(Tile::T64x64W8, 1.0, 1.0)];
        assert_eq!(pick(&near, Tile::T64x128), Tile::T64x128);
        // Faster by 0.4 ms.
        let far = [rule, timed(Tile::T64x64W8, 0.7, 0.7)];
        assert_eq!(pick(&far, Tile::T64x128), Tile::T64x64W8);
        // Its own two repeats disagree by more than it gains.
        let noisy = [rule, timed(Tile::T64x64W8, 0.4, 1.2)];
        assert_eq!(pick(&noisy, Tile::T64x128), Tile::T64x128);
        // The fastest of three.
        let three = [
            timed(Tile::T32x32, 0.9, 0.9),
            rule,
            timed(Tile::T128x64, 0.5, 0.5),
        ];
        assert_eq!(pick(&three, Tile::T64x128), Tile::T128x64);
    }
}
