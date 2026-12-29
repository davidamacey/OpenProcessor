//! `op-vision-conformance`: runs the checks against one engine and exits 0 only when none failed.
//!
//! The secret is read from a file, never from the command line, which other users of the host can
//! read.

use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

use clap::Parser;
use op_vision_conformance::{Inputs, Options, Report, Target, run};
use op_vision_proto::metadata::QueueClass;

/// Exit status when the checks could not run at all.
const COULD_NOT_RUN: u8 = 2;

/// Holds an engine of `op.vision.v1beta1` to the contract.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// The engine's address, `http://HOST:PORT` or `https://HOST:PORT`.
    #[arg(long)]
    address: String,
    /// The client name to call as.
    #[arg(long)]
    client: String,
    /// The file that holds the client's secret.
    #[arg(long)]
    secret_file: PathBuf,
    /// The queue class of the calls; none is sent without it.
    #[arg(long, value_parser = QueueClass::from_str)]
    queue_class: Option<QueueClass>,
    /// The PEM of the authority that signed the engine's certificate.
    #[arg(long)]
    ca_file: Option<PathBuf>,
    /// An image to send; give it again for more.
    #[arg(long, required = true)]
    image: Vec<PathBuf>,
    /// A video clip to send.
    #[arg(long)]
    clip: Option<PathBuf>,
    /// A file under one of the client's mounts and its size.
    #[arg(long, value_name = "KEY:SIZE", value_parser = key)]
    key: Option<(String, i64)>,
    /// A check to run; give it again for more. Without it every check runs.
    #[arg(long)]
    only: Vec<String>,
    /// The engine has no tensor layer: check L1 is not run.
    #[arg(long = "skip-layer-1")]
    skip_layer_1: bool,
    /// Also write the report as JSON to this file.
    #[arg(long)]
    json: Option<PathBuf>,
}

fn key(spec: &str) -> Result<(String, i64), String> {
    let (key, size) = spec.rsplit_once(':').ok_or("expected KEY:SIZE")?;
    let size = size.parse().map_err(|_| "the size is not a number")?;
    Ok((key.to_owned(), size))
}

fn read(path: &PathBuf) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))
}

async fn check(args: Args) -> Result<Report, String> {
    let secret =
        String::from_utf8(read(&args.secret_file)?).map_err(|_| "the secret file is not text")?;
    let target = Target {
        address: args.address,
        client: args.client,
        secret: secret.trim_end_matches(['\n', '\r']).to_owned(),
        class: args.queue_class,
        ca_certificate: args.ca_file.as_ref().map(read).transpose()?,
    };
    let inputs = Inputs {
        images: args.image.iter().map(read).collect::<Result<_, _>>()?,
        clip: args.clip.as_ref().map(read).transpose()?,
        key: args.key,
    };
    let options = Options {
        only: args.only,
        layer_1: !args.skip_layer_1,
    };
    let report = run(target, inputs, options)
        .await
        .map_err(|error| error.to_string())?;
    if let Some(path) = &args.json {
        let json = serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?;
        std::fs::write(path, json).map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(report)
}

#[tokio::main]
async fn main() -> ExitCode {
    match check(Args::parse()).await {
        Ok(report) => {
            print!("{}", report.table());
            if report.failed().is_empty() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(error) => {
            eprintln!("op-vision-conformance: {error}");
            ExitCode::from(COULD_NOT_RUN)
        }
    }
}
