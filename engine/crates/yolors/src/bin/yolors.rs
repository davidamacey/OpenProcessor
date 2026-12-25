//! `yolors`: inspect and run a converted YOLO model (`model.json` + `model.safetensors`) without a
//! card.
//!
//! ```text
//! yolors info  <model-dir> [--batch N] [--precision fp32|fp16]
//! yolors tune  <model-dir> [--table <file>] [--batch N]
//! yolors tune  <model-dir> --write <file> --card-name <name> --compute-capability <M.m>
//!              [--arm <word>] [--rule narrow]
//! yolors sweep <model-dir> --out <file> [--merge <file>] [--samples 50]
//! yolors run   <model-dir> --raw <file> [--batch N] [--top N]
//! yolors parity <model-dir> --golden <safetensors> --prefix <name>
//! yolors bench <model-dir> [--batches 1,8,16,32,64] [--precision fp32|fp16] [--samples 50]
//!              [--inputs pin.f32] [--tiles <file>]
//! ```
//!
//! `info` prints the architecture, the tensor check and the memory plan at a precision (`fp16` also
//! converts the weights and refuses one FP16 cannot hold); `run` runs planar `uint8` pixels
//! (`batch * 3 * h * w` bytes) through the host path; `parity` compares the host path with the FP32
//! reference of `yolors::reference` on a stored input; `tune` lists the tile every dense
//! convolution layer takes when served at `--batch` images (a measured table overrides the
//! heuristic), or writes a new table with `--write`; `sweep` measures the table of a model on a
//! card; `bench` times the captured graphs on a card (`--help` lists the fields of a row).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::{BatchBucket, TableCard, TuneTable, choose, layer_keys, narrow};
use yolors::Answer;
use yolors::arch::{Spec, expected_tensors, lower};
use yolors::exec::HostSession;
use yolors::exec::bench::{BenchError, Request, parse_batches, run as run_bench};
use yolors::exec::sweep::{SweepRequest, run as run_sweep};
use yolors::manifest::Manifest;
use yolors::plan;
use yolors::reference::{Weights, forward};
use yolors::weights;

#[derive(Parser)]
#[command(
    name = "yolors",
    about = "Inspect and run a converted YOLO model on the host"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// The architecture, the tensor check and the memory plan of a model.
    Info {
        /// The model folder.
        model: PathBuf,
        /// Batch size of the plan.
        #[arg(long, default_value_t = 1)]
        batch: usize,
        /// The precision of the activations (and of the dense weights, which `fp16` converts).
        #[arg(long, value_enum, default_value_t = PrecisionArg::Fp32)]
        precision: PrecisionArg,
    },
    /// Run planar `uint8` pixels through the host path.
    Run {
        /// The model folder.
        model: PathBuf,
        /// A file of `batch * 3 * h * w` bytes, planar RGB.
        #[arg(long)]
        raw: PathBuf,
        /// Images in the file.
        #[arg(long, default_value_t = 1)]
        batch: usize,
        /// Detections printed per image.
        #[arg(long, default_value_t = 10)]
        top: usize,
    },
    /// Compare the host path with the FP32 reference on a stored input.
    Parity {
        /// The model folder.
        model: PathBuf,
        /// A safetensors file holding `<prefix>/input` as `[n, 3, h, w]` floats of 0 to 255.
        #[arg(long)]
        golden: PathBuf,
        /// The tensor prefix in the file.
        #[arg(long)]
        prefix: String,
    },
    /// Time a model's captured graphs on a card and print one JSON row per batch size.
    ///
    /// Each row holds, per batch: `model`, `sha256` (of the weight file), `precision`, `batch`,
    /// `device` (name), `compute_capability`, `driver`, `cudakit`, `warmup`, `samples`;
    /// `replay_median_ms`, `replay_p10_ms`, `replay_p90_ms` and `replay_ms_per_image` (CUDA events
    /// around the graph launch only, input already on the card); `run_median_ms`, `run_p10_ms`,
    /// `run_p90_ms` and `run_ms_per_image` (the full run: upload, replay, overflow flag, read-back;
    /// host clock; a batch whose FP16 pass is not finite stops the bench with `fp16_non_finite`);
    /// `input` (`pseudo-random`, or the `--inputs` file with its row count).
    /// Times are milliseconds per batch, the median and percentiles of `--samples` runs after
    /// `--warmup` discarded ones. Needs a binary built with the `kernels` feature.
    Bench {
        /// The model folder.
        model: PathBuf,
        /// Batch sizes, comma separated.
        #[arg(long, default_value = "1,8,16,32,64")]
        batches: Batches,
        /// The precision of the session (`fp16` needs compute capability 8.0 or newer).
        #[arg(long, value_enum, default_value_t = PrecisionArg::Fp32)]
        precision: PrecisionArg,
        /// Discarded runs before the timed ones.
        #[arg(long, default_value_t = 10)]
        warmup: usize,
        /// Timed runs.
        #[arg(long, default_value_t = 50)]
        samples: usize,
        /// The card, as numbered with `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
        #[arg(long, default_value_t = 0)]
        device: u32,
        /// Real input: a file written by `scripts/research/detector_speed/input_pin.py` (shape
        /// `[rows, 3, h, w]` of the model's input, float32 bytes over 255). Each batch takes the
        /// first `batch` rows, repeating the file when it holds fewer; the row's `input` field
        /// names the file and its row count. Absent, the pixels are fixed pseudo-random ones
        /// (`input` is `pseudo-random`). A file that does not fit the model is a usage error (2).
        #[arg(long)]
        inputs: Option<PathBuf>,
        /// A tune table of this card, as `tune --write` or `sweep` write it (needs
        /// `--precision fp16`); absent, every layer takes the heuristic. A file that is not a table
        /// or is of another card is a usage error (2).
        #[arg(long)]
        tiles: Option<PathBuf>,
    },
    /// Time every tile of every dense convolution layer of a model on an idle card and write the
    /// fastest to a tune table. A layer is timed at batch 1, 8 and 16, one for each batch bucket of
    /// the table. Prints one JSON row per layer and bucket, and a warning when the heuristic's tile
    /// is faster than the picked one at batch 2 or 4. Needs a binary built with the `kernels`
    /// feature.
    Sweep {
        /// The model folder.
        model: PathBuf,
        /// The table file to write.
        #[arg(long)]
        out: PathBuf,
        /// A table of this card to add to: its rows of other layer shapes are kept.
        #[arg(long)]
        merge: Option<PathBuf>,
        /// Discarded replays before the timed ones.
        #[arg(long, default_value_t = 10)]
        warmup: usize,
        /// Timed replays; each tile is timed this often twice.
        #[arg(long, default_value_t = 50)]
        samples: usize,
        /// The card, as numbered with `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
        #[arg(long, default_value_t = 0)]
        device: u32,
    },
    /// The tile of every dense convolution layer of a model: the heuristic's, or a measured table's.
    /// With `--write`, a new tune table instead.
    Tune {
        /// The model folder.
        model: PathBuf,
        /// A tune table (JSON) written by a measured tune; absent, every layer takes the heuristic.
        #[arg(long)]
        table: Option<PathBuf>,
        /// The batch size the tiles are chosen for: the tile depends on the rows `batch x pixels`.
        #[arg(long, default_value_t = 1)]
        batch: usize,
        #[command(flatten)]
        new: NewTable,
    },
}

/// What `tune --write` puts into a new table.
#[derive(clap::Args)]
struct NewTable {
    /// Write a new tune table to this file instead of listing the tiles. It holds no rows (every
    /// layer takes the heuristic) unless `--rule` gives it some.
    #[arg(
        long,
        requires_all = ["card_name", "compute_capability"],
        conflicts_with_all = ["table", "batch"]
    )]
    write: Option<PathBuf>,
    /// The device name the driver reports for the card the table is for.
    #[arg(long, requires = "write")]
    card_name: Option<String>,
    /// That card's compute capability, `major.minor`.
    #[arg(long, requires = "write")]
    compute_capability: Option<String>,
    /// A test arm the table turns on (`gate_apart`); may be repeated.
    #[arg(long = "arm", requires = "write")]
    arms: Vec<String>,
    /// Give the table a row of this rule's tile for every layer shape of the model and every batch
    /// bucket.
    #[arg(long, value_enum, requires = "write")]
    rule: Option<Rule>,
}

/// The `--rule` values.
#[derive(Clone, Copy, clap::ValueEnum)]
enum Rule {
    /// The heuristic without the 128-row tiles.
    Narrow,
}

/// The `--batches` value: whole numbers from 1, each once.
#[derive(Clone)]
struct Batches(Vec<usize>);

impl std::str::FromStr for Batches {
    type Err = yolors::exec::bench::BatchList;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        parse_batches(text).map(Self)
    }
}

/// The `--precision` values.
#[derive(Clone, Copy, clap::ValueEnum)]
enum PrecisionArg {
    Fp32,
    Fp16,
}

impl From<PrecisionArg> for Precision {
    fn from(arg: PrecisionArg) -> Self {
        match arg {
            PrecisionArg::Fp32 => Self::Fp32,
            PrecisionArg::Fp16 => Self::Fp16,
        }
    }
}

type Failure = Box<dyn std::error::Error>;

/// The model folder: its manifest, architecture and the tensors the architecture needs.
fn open(folder: &Path) -> Result<(Manifest, Spec, Vec<yolors::arch::WeightPlan>), Failure> {
    let manifest = Manifest::read(folder)?;
    let spec = Spec::from_manifest(&manifest)?;
    let plan = expected_tensors(&spec)?;
    weights::check_manifest(&manifest, &plan)?;
    Ok((manifest, spec, plan))
}

fn info(folder: &Path, batch: usize, precision: Precision) -> Result<(), Failure> {
    let (manifest, spec, plan_of_tensors) = open(folder)?;
    let hw = manifest.input_hw()?;
    println!(
        "{} {} {} ({} classes)",
        spec.family,
        spec.scale,
        spec.task.name(),
        spec.class_names.len()
    );
    println!(
        "layers {}, tensors {}, reg_max {}, end2end {}",
        spec.layers.len(),
        plan_of_tensors.len(),
        spec.reg_max,
        spec.end2end
    );
    let lowered = lower(&spec, hw)?;
    let arena = plan::arena(&lowered.program, batch, precision)?;
    println!(
        "input {}x{}, {} launches, {} buffers, {} arena {} bytes at batch {batch}",
        hw.0,
        hw.1,
        lowered.program.steps.len(),
        lowered.program.buffers.len(),
        precision.name(),
        arena.total_bytes
    );
    if precision == Precision::Fp16 {
        let host = weights::load(folder, &manifest, &lowered.weights)?;
        let fp32_bytes: usize = host.iter().map(|w| w.len() * 4).sum();
        let stored = weights::fp16::to_fp16(&lowered.weights, host)?;
        let fp16_bytes: usize = stored
            .iter()
            .map(|w| match w {
                weights::fp16::Stored::F16(v) => v.len() * 2,
                weights::fp16::Stored::F32(v) => v.len() * 4,
            })
            .sum();
        println!(
            "weights {fp32_bytes} bytes as FP32, {fp16_bytes} bytes with the dense ones as FP16"
        );
    }
    Ok(())
}

fn tune(folder: &Path, table: Option<&Path>, batch: usize) -> Result<(), Failure> {
    let (manifest, spec, _) = open(folder)?;
    let lowered = lower(&spec, manifest.input_hw()?)?;
    let table = match table {
        Some(path) => TuneTable::read(path)?,
        None => TuneTable::new(),
    };
    let keys = layer_keys(&lowered.program);
    for key in &keys {
        let tile = table.tile(key, batch);
        let source = if tile == choose(key, batch) {
            "heuristic"
        } else {
            "measured"
        };
        println!("{key:?} -> {} ({source})", tile.entry());
    }
    println!("{} distinct dense convolution layer shapes", keys.len());
    Ok(())
}

/// The table of `tune --write`. The model is read only for `--rule`: a table with no rows does not
/// depend on it.
fn write_table(folder: &Path, out: &Path, new: &NewTable) -> Result<(), Failure> {
    let (Some(name), Some(capability)) = (&new.card_name, &new.compute_capability) else {
        return Err("--write needs --card-name and --compute-capability".into());
    };
    let mut table = TuneTable::for_card(TableCard {
        name: name.clone(),
        compute_capability: capability.clone(),
    });
    for arm in &new.arms {
        table.add_arm(arm)?;
    }
    if let Some(Rule::Narrow) = new.rule {
        let (manifest, spec, _) = open(folder)?;
        let lowered = lower(&spec, manifest.input_hw()?)?;
        for key in layer_keys(&lowered.program) {
            for bucket in BatchBucket::ALL {
                table.record(key, bucket, narrow(&key, bucket.representative()));
            }
        }
    }
    std::fs::write(out, table.to_json()?)?;
    println!("{} rows written to {}", table.len(), out.display());
    Ok(())
}

fn sweep(request: &SweepRequest<'_>) -> Result<(), Failure> {
    run_sweep(request, |row| {
        println!(
            "{}",
            serde_json::to_string(row).expect("a row of numbers and strings serialises")
        );
        if !row.rule_faster_at.is_empty() {
            eprintln!(
                "yolors: warning: {:?}: the heuristic's tile is faster than {} at batch {:?}",
                row.key, row.picked, row.rule_faster_at
            );
        }
    })?;
    Ok(())
}

fn session(folder: &Path) -> Result<(Manifest, Spec, HostSession), Failure> {
    let (manifest, spec, tensors) = open(folder)?;
    let loaded = weights::load(folder, &manifest, &tensors)?;
    let (session, _) = HostSession::new(&spec, manifest.input_hw()?, loaded)?;
    Ok((manifest, spec, session))
}

fn run(folder: &Path, raw: &Path, batch: usize, top: usize) -> Result<(), Failure> {
    let (_, spec, session) = session(folder)?;
    let input = std::fs::read(raw)?;
    let name_of = |class: u32| {
        spec.class_names
            .get(class as usize)
            .map_or("?", String::as_str)
    };
    for (i, answer) in session.run(batch, &input)?.iter().enumerate() {
        match answer {
            Answer::Detections(found) => {
                for d in found.rows.iter().take(top) {
                    println!("{i} {} {:.4} {:?}", name_of(d.class), d.score, d.bbox);
                }
            }
            Answer::Oriented(found) => {
                for d in found.rows.iter().take(top) {
                    println!(
                        "{i} {} {:.4} {:?} angle {:.4}",
                        name_of(d.class),
                        d.score,
                        d.rbox,
                        d.angle
                    );
                }
            }
            Answer::Segmented(found) => {
                for d in found.rows.iter().take(top) {
                    let pixels = d.mask.iter().filter(|v| **v != 0).count();
                    println!(
                        "{i} {} {:.4} {:?} mask {pixels} pixels",
                        name_of(d.detection.class),
                        d.detection.score,
                        d.detection.bbox
                    );
                }
            }
            Answer::Posed(found) => {
                for d in found.rows.iter().take(top) {
                    println!(
                        "{i} {} {:.4} {:?} {} keypoints",
                        name_of(d.detection.class),
                        d.detection.score,
                        d.detection.bbox,
                        d.keypoints.len()
                    );
                }
            }
            Answer::Classes(found) => {
                for (class, p) in found.top_k(top) {
                    println!("{i} {} {p:.4}", name_of(class));
                }
            }
        }
    }
    Ok(())
}

/// The values of one image's answer in the layout of the reference's `rows`.
fn flatten(answer: &Answer) -> Vec<f32> {
    match answer {
        Answer::Detections(found) => found
            .rows
            .iter()
            .flat_map(|d| {
                [
                    d.bbox[0],
                    d.bbox[1],
                    d.bbox[2],
                    d.bbox[3],
                    d.score,
                    d.class as f32,
                ]
            })
            .collect(),
        Answer::Oriented(found) => found
            .rows
            .iter()
            .flat_map(|d| {
                [
                    d.rbox[0],
                    d.rbox[1],
                    d.rbox[2],
                    d.rbox[3],
                    d.score,
                    d.class as f32,
                    d.angle,
                ]
            })
            .collect(),
        Answer::Segmented(found) => found
            .rows
            .iter()
            .flat_map(|d| {
                let b = d.detection.bbox;
                [
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                    d.detection.score,
                    d.detection.class as f32,
                ]
                .into_iter()
                .chain(d.coefficients.iter().copied())
            })
            .collect(),
        Answer::Posed(found) => found
            .rows
            .iter()
            .flat_map(|d| {
                let b = d.detection.bbox;
                [
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                    d.detection.score,
                    d.detection.class as f32,
                ]
                .into_iter()
                .chain(
                    d.keypoints
                        .iter()
                        .flat_map(|k| [k.x, k.y].into_iter().chain(k.visible)),
                )
            })
            .collect(),
        Answer::Classes(found) => found.probs.clone(),
    }
}

fn parity(folder: &Path, golden: &Path, prefix: &str) -> Result<(), Failure> {
    let (manifest, spec, session) = session(folder)?;
    let stored = Weights::read(golden)?;
    let input = stored.get(&format!("{prefix}/input"));
    let n = input.shape[0];
    let bytes: Vec<u8> = input.data.iter().map(|v| *v as u8).collect();
    let host = session.run(n, &bytes)?;
    let reference = forward(
        &spec,
        &Weights::read(&folder.join(&manifest.file.name))?,
        input,
    );
    let per_image = reference.rows.data.len() / n;
    let mut worst = 0.0f32;
    for (image, found) in host.iter().enumerate() {
        let want = &reference.rows.data[image * per_image..(image + 1) * per_image];
        worst = flatten(found)
            .iter()
            .zip(want)
            .fold(worst, |a, (g, w)| a.max((g - w).abs()));
    }
    println!("max abs difference {worst:e} over {n} images");
    Ok(())
}

fn bench(request: &Request<'_>) -> Result<(), Failure> {
    run_bench(request, |row| {
        println!(
            "{}",
            serde_json::to_string(row).expect("a row of numbers and strings serialises")
        );
    })?;
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match &cli.command {
        Command::Info {
            model,
            batch,
            precision,
        } => info(model, *batch, (*precision).into()),
        Command::Tune {
            model,
            table,
            batch,
            new,
        } => match &new.write {
            Some(out) => write_table(model, out, new),
            None => tune(model, table.as_deref(), *batch),
        },
        Command::Sweep {
            model,
            out,
            merge,
            warmup,
            samples,
            device,
        } => sweep(&SweepRequest {
            model,
            out,
            merge: merge.as_deref(),
            warmup: *warmup,
            samples: *samples,
            device: *device,
        }),
        Command::Run {
            model,
            raw,
            batch,
            top,
        } => run(model, raw, *batch, *top),
        Command::Parity {
            model,
            golden,
            prefix,
        } => parity(model, golden, prefix),
        Command::Bench {
            model,
            batches,
            precision,
            warmup,
            samples,
            device,
            inputs,
            tiles,
        } => bench(&Request {
            model,
            batches: &batches.0,
            precision: (*precision).into(),
            warmup: *warmup,
            samples: *samples,
            device: *device,
            inputs: inputs.as_deref(),
            tiles: tiles.as_deref(),
        }),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("yolors: {e}");
            if e.downcast_ref::<BenchError>()
                .is_some_and(BenchError::is_usage)
            {
                ExitCode::from(2)
            } else {
                ExitCode::FAILURE
            }
        }
    }
}
