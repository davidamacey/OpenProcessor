//! `yolors`: inspect and run a converted YOLO model (`model.json` + `model.safetensors`) without a
//! card.
//!
//! ```text
//! yolors info  <model-dir> [--batch N] [--precision fp32|fp16]
//! yolors tune  <model-dir> [--table <file>]
//! yolors run   <model-dir> --raw <file> [--batch N] [--top N]
//! yolors parity <model-dir> --golden <safetensors> --prefix <name>
//! ```
//!
//! `info` prints the architecture, the tensor check and the memory plan at a precision (`fp16` also
//! converts the weights and refuses one FP16 cannot hold); `run` runs planar `uint8` pixels
//! (`batch * 3 * h * w` bytes) through the host path; `parity` compares the host path with the FP32
//! reference of `yolors::reference` on a stored input; `tune` lists the tile every dense
//! convolution layer takes (a measured table overrides the heuristic). `bench` needs the device
//! executor and refuses with a message until it exists.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::{TuneTable, choose, layer_keys};
use yolors::Answer;
use yolors::arch::{Spec, expected_tensors, lower};
use yolors::exec::HostSession;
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
    /// Timing (needs the device executor).
    Bench,
    /// The tile of every dense convolution layer of a model: the heuristic's, or a measured table's.
    Tune {
        /// The model folder.
        model: PathBuf,
        /// A tune table (JSON) written by a measured tune; absent, every layer takes the heuristic.
        #[arg(long)]
        table: Option<PathBuf>,
    },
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

fn tune(folder: &Path, table: Option<&Path>) -> Result<(), Failure> {
    let (manifest, spec, _) = open(folder)?;
    let lowered = lower(&spec, manifest.input_hw()?)?;
    let table = match table {
        Some(path) => TuneTable::from_json(&std::fs::read_to_string(path)?)?,
        None => TuneTable::new(),
    };
    let keys = layer_keys(&lowered.program);
    for key in &keys {
        let tile = table.tile(key);
        let source = if tile == choose(key) {
            "heuristic"
        } else {
            "measured"
        };
        println!("{key:?} -> {} ({source})", tile.entry());
    }
    println!("{} distinct dense convolution layer shapes", keys.len());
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

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match &cli.command {
        Command::Info {
            model,
            batch,
            precision,
        } => info(model, *batch, (*precision).into()),
        Command::Tune { model, table } => tune(model, table.as_deref()),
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
        Command::Bench => {
            eprintln!(
                "yolors: this subcommand needs the device executor (card P2.4); nothing was run"
            );
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("yolors: {e}");
            ExitCode::FAILURE
        }
    }
}
