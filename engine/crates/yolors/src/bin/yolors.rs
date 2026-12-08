//! `yolors`: inspect and run a converted YOLO model (`model.json` + `model.safetensors`) without a
//! card.
//!
//! ```text
//! yolors info  <model-dir> [--input-size HxW] [--batch N]
//! yolors run   <model-dir> --raw <file> [--batch N] [--top N]
//! yolors parity <model-dir> --golden <safetensors> --prefix <name>
//! ```
//!
//! `info` prints the architecture, the tensor check and the memory plan; `run` runs planar `uint8`
//! pixels (`batch * 3 * h * w` bytes) through the host path; `parity` compares the host path with
//! the FP32 reference of `yolors::reference` on a stored input. `bench` and `tune` need the
//! device executor and refuse with a message until it exists.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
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
    /// Convolution tuning (needs the device executor).
    Tune,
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

fn info(folder: &Path, batch: usize) -> Result<(), Failure> {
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
    let arena = plan::arena(&lowered.program, batch)?;
    println!(
        "input {}x{}, {} launches, {} buffers, arena {} bytes at batch {batch}",
        hw.0,
        hw.1,
        lowered.program.steps.len(),
        lowered.program.buffers.len(),
        arena.total_bytes
    );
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
    for (i, found) in session.run(batch, &input)?.iter().enumerate() {
        for d in found.rows.iter().take(top) {
            let name = spec
                .class_names
                .get(d.class as usize)
                .map_or("?", String::as_str);
            println!("{i} {name} {:.4} {:?}", d.score, d.bbox);
        }
    }
    Ok(())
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
    let mut worst = 0.0f32;
    for (image, found) in host.iter().enumerate() {
        let k = reference.rows.shape[1];
        for (r, d) in found.rows.iter().enumerate() {
            let want = &reference.rows.data[(image * k + r) * 6..(image * k + r) * 6 + 6];
            let got = [
                d.bbox[0],
                d.bbox[1],
                d.bbox[2],
                d.bbox[3],
                d.score,
                d.class as f32,
            ];
            worst = got
                .iter()
                .zip(want)
                .fold(worst, |a, (g, w)| a.max((g - w).abs()));
        }
    }
    println!("max abs difference {worst:e} over {n} images");
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match &cli.command {
        Command::Info { model, batch } => info(model, *batch),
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
        Command::Bench | Command::Tune => {
            eprintln!(
                "yolors: this subcommand needs the device executor (cards P2.3 and P2.4); nothing was run"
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
