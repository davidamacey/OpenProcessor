//! The subcommands: what the command line means, and the wiring of the sources a row reads.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Args, Subcommand};
use op_engine_client::input::source_document;
use op_engine_client::{Credentials, DEFAULT_CLIENT, QueueClass};
use op_local_file::{FileClaim, FileRef};

use crate::answers::Answers;
use crate::cgroup::Cgroup;
use crate::client::{self, Client, EngineClient};
use crate::gpu::{NvmlSource, SAMPLE_INTERVAL, Sampler};
use crate::list::PhotoList;
use crate::measure::{Gpu, Setup, measure};
use crate::plan::PlanFile;
use crate::row::{EngineEvidence, Row};

/// The subcommand: which measurement or readiness check to run.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Measure an engine at an address: a closed loop of photos in flight, protocol version 1.
    Engine(Box<EngineArgs>),
    /// Exit 0 when the server answers `ServerReady` and `ModelReady` for a model.
    Ready(ReadyArgs),
}

/// Arguments of every measured row.
#[derive(Debug, Args)]
pub struct Common {
    /// The photo list: one path per line.
    #[arg(long)]
    pub list: PathBuf,
    /// The plan JSON every photo carries (written by `gpu_prep_parity.py plan`).
    #[arg(long)]
    pub plan_file: PathBuf,
    /// Photos in flight.
    #[arg(long)]
    pub in_flight: usize,
    /// Seconds of load before the window opens; those photos are not measured.
    #[arg(long, default_value_t = 5.0)]
    pub warmup_s: f64,
    /// Seconds of the measured window.
    #[arg(long, default_value_t = 20.0)]
    pub window_s: f64,
    /// Name of this arm, recorded in the row.
    #[arg(long, default_value = "")]
    pub label: String,
    /// Append the row to this file as one JSON line (it is also printed).
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Write one JSON line per photo answered to this file (replacing it): the list `index`, the
    /// `discrete` and `all` digests of its answer, and whether it was `unstable`.
    #[arg(long)]
    pub answers_out: Option<PathBuf>,
    /// The cgroup v2 `cpu.stat` of the engine measured. Memory files beside it are read too.
    #[arg(long)]
    pub cpu_stat: Option<PathBuf>,
    /// The model server's gRPC address, for the statistics deltas.
    #[arg(
        long,
        conflicts_with = "no_stats",
        required_unless_present = "no_stats"
    )]
    pub stats_url: Option<String>,
    /// Take no statistics from the model server: the row has no `model_server` evidence.
    #[arg(long)]
    pub no_stats: bool,
    /// The card to sample (its PCI bus id as NVML names it, for example `00000000:C1:00.0`).
    #[arg(long, conflicts_with = "no_gpu", required_unless_present = "no_gpu")]
    pub gpu_bus_id: Option<String>,
    /// Sample no GPU: the row has no `gpu` evidence.
    #[arg(long)]
    pub no_gpu: bool,
    /// Exit 0 even when photos failed (fault runs); the row still counts them.
    #[arg(long)]
    pub allow_failures: bool,
}

/// How the load client signs in to an engine that asks for it. The statistics connection to the
/// model server is never signed: it is another server.
#[derive(Debug, Args)]
pub struct SignInArgs {
    /// The file holding the client's secret. Without it no sign-in is sent.
    #[arg(long)]
    pub secret_file: Option<PathBuf>,
    /// The client's name in the engine's clients file.
    #[arg(long, requires = "secret_file", default_value = DEFAULT_CLIENT)]
    pub client: String,
    /// The queue class of the calls: live, interactive, bulk or backfill.
    #[arg(long, requires = "secret_file", default_value = "bulk")]
    pub queue_class: QueueClass,
}

impl SignInArgs {
    fn credentials(&self) -> Result<Option<Credentials>, Failure> {
        self.secret_file
            .as_deref()
            .map(|file| {
                Credentials::new(&self.client, file, self.queue_class).map_err(|e| e.to_string())
            })
            .transpose()
    }
}

/// Arguments of the `engine` mode.
#[derive(Debug, Args)]
pub struct EngineArgs {
    /// The arguments every measured row takes.
    #[command(flatten)]
    pub common: Common,
    /// The sign-in at the engine.
    #[command(flatten)]
    pub sign_in: SignInArgs,
    /// The engine's gRPC address.
    #[arg(long)]
    pub url: String,
    /// HTTP/2 connections to the engine.
    #[arg(long, default_value_t = 4)]
    pub channels: usize,
    /// One photo's timeout (the API's is 120 s).
    #[arg(long, default_value_t = 120.0)]
    pub timeout_s: f64,
    /// Ask the engine to read each photo itself (native engine only): the directory the list's
    /// photos are under, which the engine has mounted as its source root. A photo
    /// `<DIR>/a/b.jpg` is sent as the key `source/a/b.jpg` with its size and imohash.
    #[arg(long)]
    pub keys_root: Option<PathBuf>,
    /// Ask the engine to write each photo's derived files (the crops of its objects and its
    /// `grid_360` thumbnail) into its store under this folder, relative to the store root, for
    /// example `projects/1/derived` (native engine only). The image id is the first 32 hex
    /// characters of the photo's SHA-256.
    #[arg(long)]
    pub derived_dir: Option<String>,
}

/// Arguments of the `ready` check.
#[derive(Debug, Args)]
pub struct ReadyArgs {
    /// The gRPC address to ask.
    #[arg(long)]
    pub url: String,
    /// The model asked after: `frame_engine` for an engine, a model's name for the model server.
    #[arg(long, default_value = client::MODEL)]
    pub model: String,
    /// Seconds to wait for each call.
    #[arg(long, default_value_t = 5.0)]
    pub timeout_s: f64,
    /// The sign-in at the server.
    #[command(flatten)]
    pub sign_in: SignInArgs,
}

/// An error in the command line's meaning or a source that cannot be opened: nothing measured.
pub type Failure = String;

/// A positive, finite number of seconds as a `Duration`; `label` names the option in the error.
///
/// # Errors
///
/// Returns `Err` when `v` is zero, negative, infinite or NaN.
pub fn secs(label: &str, v: f64) -> Result<Duration, Failure> {
    if v.is_finite() && v > 0.0 {
        Ok(Duration::from_secs_f64(v))
    } else {
        Err(format!("{label} must be a positive number of seconds"))
    }
}

/// Run one subcommand and give the process exit code: 0 on success (for a measured row, no failed photo unless `--allow-failures`), 1 for a not-ready server or a missing region prefix, 3 for failed photos.
///
/// # Errors
///
/// Returns `Err` when an option is invalid, an input cannot be opened, the server cannot be reached or is not ready for a measured mode, or the row cannot be written.
pub async fn run(command: Command, argv: Vec<String>) -> Result<ExitCode, Failure> {
    match command {
        Command::Engine(a) => engine(*a, argv).await,
        Command::Ready(a) => ready(&a).await,
    }
}

async fn ready(a: &ReadyArgs) -> Result<ExitCode, Failure> {
    let timeout = secs("--timeout-s", a.timeout_s)?;
    let credentials = a.sign_in.credentials()?;
    let mut clients = client::connect(&a.url, 1, timeout, credentials.as_ref()).await?;
    let ready = client::is_ready(&mut clients[0], &a.model, timeout).await?;
    println!("{}", if ready { "ready" } else { "not ready" });
    Ok(if ready {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

/// The inputs every mode shares, read before any clock starts.
pub struct Prepared {
    /// The photos, held in memory, with the hash of their list file.
    pub list: PhotoList,
    /// The plan every photo carries.
    pub plan: PlanFile,
    /// How long the loop runs before the window opens.
    pub warmup: Duration,
    /// How long the measured window lasts.
    pub window: Duration,
    /// The measured process's cgroup, when `--cpu-stat` is given.
    pub cgroup: Option<Cgroup>,
    /// The model server's address and one channel to it, when `--stats-url` is given.
    pub stats: Option<(String, Client)>,
    /// The sampled card and the sampler that reads it, when `--gpu-bus-id` is given.
    pub gpu: Option<Gpu>,
}

/// Read the list and the plan, connect the statistics channel and start the GPU sampler, all before any clock starts.
///
/// # Errors
///
/// Returns `Err` when `--in-flight` is 0, a duration is not positive, the list or the plan cannot be loaded, the model server cannot be connected, or the card cannot be opened.
pub async fn prepare(c: &Common) -> Result<Prepared, Failure> {
    if c.in_flight == 0 {
        return Err("--in-flight must be at least 1".into());
    }
    let warmup = secs("--warmup-s", c.warmup_s)?;
    let window = secs("--window-s", c.window_s)?;
    let list = PhotoList::load(&c.list).map_err(|e| format!("list: {e}"))?;
    let plan = PlanFile::load(&c.plan_file).map_err(|e| format!("plan: {e}"))?;
    let stats = match &c.stats_url {
        Some(url) => {
            let mut clients = client::connect(url, 1, Duration::from_secs(10), None).await?;
            Some((url.clone(), clients.remove(0)))
        }
        None => None,
    };
    let gpu = match &c.gpu_bus_id {
        Some(bus_id) => {
            let (source, identity) = NvmlSource::open(bus_id)?;
            Some(Gpu {
                sampler: Sampler::start(source, SAMPLE_INTERVAL),
                identity,
            })
        }
        None => None,
    };
    Ok(Prepared {
        list,
        plan,
        warmup,
        window,
        cgroup: c.cpu_stat.clone().map(Cgroup::new),
        stats,
        gpu,
    })
}

/// The `source` document of each photo of `list` as a file under `root`: the key
/// `source/<path below root>` and the size and imohash of the photo's bytes.
fn source_documents(list: &PhotoList, root: &Path) -> Result<Vec<String>, Failure> {
    let mut out = Vec::with_capacity(list.files.len());
    for (file, bytes) in list.files.iter().zip(&list.photos) {
        let below = file.strip_prefix(root).map_err(|_| {
            format!(
                "{} is not under --keys-root {}",
                file.display(),
                root.display()
            )
        })?;
        let key = format!("source/{}", below.display());
        let reference = FileRef::new(&key, FileClaim::of(bytes)).map_err(|e| e.to_string())?;
        out.push(source_document(&reference).map_err(|e| e.to_string())?);
    }
    Ok(out)
}

async fn engine(a: EngineArgs, argv: Vec<String>) -> Result<ExitCode, Failure> {
    let timeout = secs("--timeout-s", a.timeout_s)?;
    let credentials = a.sign_in.credentials()?;
    let p = prepare(&a.common).await?;
    let mut clients = client::connect(&a.url, a.channels, timeout, credentials.as_ref()).await?;
    if !client::is_ready(&mut clients[0], client::MODEL, Duration::from_secs(5)).await? {
        return Err(format!("{} is not ready: nothing measured", a.url));
    }
    let client = match &a.keys_root {
        Some(root) => {
            let documents = source_documents(&p.list, root)?;
            EngineClient::by_key(clients, &documents, &p.plan.text, timeout)
        }
        None => EngineClient::new(clients, &p.list.photos, &p.plan.text, timeout),
    };
    let exchange = Arc::new(match &a.derived_dir {
        Some(dir) => client.with_derived(dir, &p.list.photos),
        None => client,
    });
    let setup = Setup {
        mode: "engine",
        label: a.common.label.clone(),
        command: argv,
        list: p.list,
        plan: p.plan,
        plan_path: a.common.plan_file.display().to_string(),
        in_flight: a.common.in_flight,
        warmup: p.warmup,
        window: p.window,
        cgroup: p.cgroup,
        stats: p.stats,
        gpu: p.gpu,
        engine: Some(EngineEvidence {
            address: a.url,
            channels: a.channels,
            timeout_s: a.timeout_s,
        }),
    };
    let (row, answers) = measure(setup, exchange).await;
    finish(&a.common, row, &answers)
}

/// Write the row and the answers file, say the row in one line on stderr, and decide the exit
/// code.
///
/// # Errors
///
/// Returns `Err` when the row cannot be serialised, the `--out` file cannot be opened or written,
/// or the `--answers-out` file cannot be written.
pub fn finish(c: &Common, row: Row, answers: &Answers) -> Result<ExitCode, Failure> {
    let line = serde_json::to_string(&row).map_err(|e| format!("row: {e}"))?;
    println!("{line}");
    if let Some(path) = &c.out {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        writeln!(file, "{line}").map_err(|e| format!("{}: {e}", path.display()))?;
    }
    if let Some(path) = &c.answers_out {
        std::fs::write(path, answers.json_lines())
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    eprintln!(
        "{} {}: {:.1} photos/s, p50 {:.1} ms, p99 {:.1} ms, failed {}",
        row.mode, row.label, row.photos_per_s, row.p50_ms, row.p99_ms, row.failed
    );
    let clean = row.failed == 0 && row.photos > 0;
    Ok(if clean || c.allow_failures {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(3)
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use clap::Parser;

    use super::*;

    #[derive(Debug, Parser)]
    struct Line {
        #[command(subcommand)]
        command: Command,
    }

    fn ready_line(extra: &[&str]) -> Result<SignInArgs, clap::Error> {
        let mut words = vec!["op-fe-loadgen", "ready", "--url", "host:1"];
        words.extend_from_slice(extra);
        match Line::try_parse_from(words)?.command {
            Command::Ready(ready) => Ok(ready.sign_in),
            Command::Engine(_) => unreachable!("the line says ready"),
        }
    }

    #[test]
    fn the_name_and_the_class_mean_nothing_without_a_secret_file() {
        let none = ready_line(&[]).unwrap();
        assert_eq!(none.secret_file, None);
        assert_eq!(none.credentials(), Ok(None));
        let signed = ready_line(&["--secret-file", "/run/s"]).unwrap();
        assert_eq!(
            (signed.client.as_str(), signed.queue_class),
            ("openprocessor", QueueClass::Bulk)
        );
        let named = ready_line(&[
            "--secret-file",
            "/run/s",
            "--client",
            "bench-person",
            "--queue-class",
            "interactive",
        ])
        .unwrap();
        assert_eq!(
            (named.client.as_str(), named.queue_class),
            ("bench-person", QueueClass::Interactive)
        );
        assert!(ready_line(&["--client", "bench-person"]).is_err());
        assert!(ready_line(&["--queue-class", "live"]).is_err());
        assert!(ready_line(&["--secret-file", "/run/s", "--queue-class", "urgent"]).is_err());
    }

    #[test]
    fn a_duration_must_be_a_positive_number_of_seconds() {
        assert_eq!(secs("x", 1.5).unwrap(), Duration::from_millis(1500));
        assert!(secs("x", 0.0).is_err());
        assert!(secs("x", -1.0).is_err());
        assert!(secs("x", f64::NAN).is_err());
    }

    #[test]
    fn a_run_by_key_names_each_photo_below_the_root_with_its_size_and_hash() {
        let dir = std::env::temp_dir().join(format!("op-fe-loadgen-keys-{}", std::process::id()));
        fs::create_dir_all(dir.join("set/sub")).unwrap();
        fs::write(dir.join("set/a.jpg"), b"aaaa").unwrap();
        fs::write(dir.join("set/sub/b.jpg"), b"bbbbbb").unwrap();
        let text = format!(
            "{}\n{}\n",
            dir.join("set/a.jpg").display(),
            dir.join("set/sub/b.jpg").display()
        );
        fs::write(dir.join("list.txt"), text).unwrap();
        let list = PhotoList::load(&dir.join("list.txt")).unwrap();
        let documents = source_documents(&list, &dir.join("set")).unwrap();
        let hash = |bytes: &[u8]| FileClaim::of(bytes).imohash.to_hex();
        assert_eq!(
            documents,
            [
                format!(
                    r#"{{"imohash": "{}", "key": "source/a.jpg", "size": 4}}"#,
                    hash(b"aaaa")
                ),
                format!(
                    r#"{{"imohash": "{}", "key": "source/sub/b.jpg", "size": 6}}"#,
                    hash(b"bbbbbb")
                ),
            ]
        );
        let outside = source_documents(&list, &dir.join("elsewhere")).unwrap_err();
        assert!(outside.contains("is not under --keys-root"), "{outside}");
        fs::remove_dir_all(&dir).unwrap();
    }
}
