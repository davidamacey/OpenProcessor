//! `op-frame-engine`: the frame engine process (plan 17 section 5 N0).
//!
//! Start, serve, drain on SIGTERM (readiness turns false, photos in flight get
//! `OP_FRAME_ENGINE_DRAIN_SECONDS`), exit 0; a lost CUDA context ends the process with 1 for the
//! restart policy. The pipeline that makes the answers is chosen by `--pipeline`: `stub` needs no
//! GPU, `gpu` is the engine (device 0 as `CUDA_VISIBLE_DEVICES` numbers it). Subcommands:
//! `health` (the container's health check: the running engine answers `ModelReady`),
//! `self-check` (one photo through plans F and C on the card, one line per stage), and
//! `engines needed` and `engines check` (the TensorRT engines the settings need and their status,
//! plan 09 section 4.3), and `host-decode` (what the host route makes of a photo, on the CPU, no card:
//! plan 08 section 4.11).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, Subcommand, ValueEnum};
use frame_engine::engine::native::stub_repository;
use frame_engine::engine::sidecar_lease::SideCar;
use frame_engine::engine::{GpuPipeline, read_roots};
use frame_engine::front::door::Door;
use frame_engine::front::door::reload::{self, Hangup};
use frame_engine::front::door::settings::{DoorSettings, Published, clients_file};
use frame_engine::front::vision::Vision;
use frame_engine::front::vision::clips::{ClipSpool, Desk, VideoClips};
use frame_engine::front::vision::masks::{MaskDesk, Polling, RemoteMasks};
use frame_engine::front::{
    Front, FrontConfig, Keepalive, Ports, PublishedListener, ServeConfig, serve,
};
use frame_engine::health;
use frame_engine::host;
use frame_engine::metrics::{self, Metrics};
use frame_engine::models::trt::needed;
use frame_engine::photo::derived_files::DerivedStore;
use frame_engine::pipeline::Pipeline;
use frame_engine::refused::{self, Held};
use frame_engine::restart::{self, Ledger};
use frame_engine::self_check::{self, Models};
use frame_engine::settings::Settings;
use frame_engine::stub::StubPipeline;
use frame_engine::stub_clips::StubClips;
use frame_engine::stub_masks::StubMasks;
use frame_engine::video::service::VideoService;
use frame_engine::video::wiring::{self as video, VideoTask};
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};

/// Threads of the network runtime (the tonic front, the metrics endpoint, the health tick).
/// The throwaway pipeline used 4; N0's sweep by thread role decides (plan 17 decision 4.2).
const NETWORK_THREADS: usize = 4;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PipelineChoice {
    /// Answers every branch with deterministic tensors; no CUDA, no model.
    Stub,
    /// Decodes on the card and runs the models in process.
    Gpu,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Exit 0 when the engine on `OP_FRAME_ENGINE_PORT` answers `ModelReady`, 1 otherwise.
    Health {
        #[arg(long, default_value_t = 2.0)]
        timeout_seconds: f64,
    },
    /// Start the GPU pipeline, load the plans' models from `OP_FRAME_ENGINE_MODEL_DIR` and run one
    /// photo through plan F and plan C, one line per stage; exit 1 on any failure.
    SelfCheck {
        /// A JPEG to use instead of the built-in pattern (which has no objects to crop).
        #[arg(long)]
        photo: Option<PathBuf>,
        #[arg(long, default_value = "yolov11_small_trt_end2end")]
        detector: String,
        #[arg(long, default_value = "pe_image_encoder")]
        frame_encoder: String,
        #[arg(long, default_value = "pe_crop_encoder")]
        crop_encoder: String,
        /// Seconds each of the plans' models may take to load.
        #[arg(long, default_value_t = 30.0)]
        ready_seconds: f64,
    },
    /// The TensorRT engines the settings need (plan 09 section 4.3).
    Engines {
        #[command(subcommand)]
        action: EnginesAction,
    },
    /// What the host route makes of a photo, on the CPU with no card: why a photo is refused, or its
    /// upright frame as PNG (`host::admit_detailed` and `host::decode`, the engine's own decode).
    HostDecode(HostDecodeArgs),
}

#[derive(Debug, clap::Args)]
#[command(group(clap::ArgGroup::new("what").required(true).args(["png", "sweep"])))]
struct HostDecodeArgs {
    /// Write the upright frame of FILE to OUT as PNG, with no colour profile: `--png OUT FILE`.
    #[arg(long, num_args = 2, value_names = ["OUT", "FILE"])]
    png: Option<Vec<PathBuf>>,
    /// A text file naming one photo per line (relative to `--root`): print one JSON line per photo with
    /// its status, container, size, need, seconds and refusal reason.
    #[arg(long, requires = "root")]
    sweep: Option<PathBuf>,
    /// The folder the names of `--sweep` are relative to.
    #[arg(long)]
    root: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum EnginesAction {
    /// Print one JSON request line per engine the settings need, for `export/trt/build_engines.py
    /// --needed`.
    Needed {
        /// The model repository (default `OP_FRAME_ENGINE_MODEL_DIR`).
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Every model of the repository, not only `OP_FRAME_ENGINE_PRELOAD`.
        #[arg(long)]
        all: bool,
    },
    /// Print each needed engine's status (current, missing, corrupt or stale with the field) for
    /// this card and library; exit 0 only when every one is current.
    Check {
        /// The model repository (default `OP_FRAME_ENGINE_MODEL_DIR`).
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Every model of the repository, not only `OP_FRAME_ENGINE_PRELOAD`.
        #[arg(long)]
        all: bool,
    },
}

/// `engines needed` and `engines check`: the lines on stdout, and whether every engine is current
/// (always true for `needed`).
fn engines(action: &EnginesAction, settings: &Settings) -> Result<(Vec<String>, bool), String> {
    let (dir, all, check) = match action {
        EnginesAction::Needed { model_dir, all } => (model_dir, *all, false),
        EnginesAction::Check { model_dir, all } => (model_dir, *all, true),
    };
    let root = dir
        .clone()
        .or_else(|| settings.native.model_dir.clone())
        .ok_or("no repository: pass --model-dir or set OP_FRAME_ENGINE_MODEL_DIR")?;
    let needs = needed::needed(&root, &settings.native, all)?;
    for why in &needs.unsupplied {
        tracing::warn!("engines: {why}");
    }
    if !needs.not_installed.is_empty() {
        tracing::info!(
            "engines: no engine is requested for the models with no weights installed: {}",
            needs.not_installed.join(", ")
        );
    }
    let wanted = needs.engines;
    if !check {
        return Ok((wanted.iter().map(needed::Needed::line).collect(), true));
    }
    let host = needed::host(&settings.native);
    let mut whole = true;
    let lines = wanted
        .iter()
        .map(|n| {
            let (line, current) = needed::check_line(n, host.as_ref().map_err(Clone::clone));
            whole &= current;
            line
        })
        .collect();
    Ok((lines, whole))
}

#[derive(Debug, Parser)]
#[command(
    version,
    about = "The OpenProcessor frame engine, protocol version 1",
    subcommand_negates_reqs = true
)]
struct Args {
    #[arg(long, value_enum, required = true)]
    pipeline: Option<PipelineChoice>,
    /// The stub is not ready while this file exists (read by the health tick).
    #[arg(long)]
    stub_not_ready_file: Option<PathBuf>,
    /// The stub reads one word from this file at every probe and every photo: `not_ready`,
    /// `unavailable` or `overloaded`; no file or an empty one is normal operation.
    #[arg(long)]
    stub_mode_file: Option<PathBuf>,
    /// The stub decodes a photo that is not `stub:` text and answers from its pixels (the live
    /// harness's engine); without it every plain photo gets the same fixed answer.
    #[arg(long)]
    stub_decode: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

fn main() -> ExitCode {
    let mut args = Args::parse();
    // Services log to stderr, as `op_server` and `op_segmenter` do; `fmt()` writes to stdout unless told
    // otherwise (https://docs.rs/tracing-subscriber/latest/tracing_subscriber/fmt/index.html).
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_writer(std::io::stderr)
        .init();
    let settings = match Settings::from_env() {
        Ok(settings) => settings,
        Err(refusal) => {
            tracing::error!("{refusal}");
            return ExitCode::FAILURE;
        }
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(NETWORK_THREADS)
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(e) => {
            tracing::error!("cannot start the runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    let outcome = runtime.block_on(async {
        match args.command.take() {
            Some(Command::Health { timeout_seconds }) => {
                let wait = Duration::from_secs_f64(timeout_seconds);
                match health::check(settings.port, wait, clients_file().as_deref()).await {
                    Ok(true) => Ok(ExitCode::SUCCESS),
                    Ok(false) => {
                        tracing::error!("the engine on port {} is not ready", settings.port);
                        Ok(ExitCode::FAILURE)
                    }
                    Err(e) => Err(e.into()),
                }
            }
            Some(Command::SelfCheck {
                photo,
                detector,
                frame_encoder,
                crop_encoder,
                ready_seconds,
            }) => {
                let models = Models {
                    detector,
                    frame_encoder,
                    crop_encoder,
                };
                let wait = Duration::from_secs_f64(ready_seconds);
                Ok(if self_check::run(&settings, &models, photo, wait).await {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                })
            }
            Some(Command::Engines { action }) => Ok(engines_exit(&action, &settings)),
            Some(Command::HostDecode(args)) => Ok(host_decode_exit(&args, &settings)),
            None => serving(settings, args).await,
        }
    });
    match outcome {
        Ok(code) => code,
        Err(e) => {
            tracing::error!("{e}");
            ExitCode::FAILURE
        }
    }
}

/// Prints the lines of `engines needed` or `engines check` to stdout: 0 when every engine is
/// current (always for `needed`), 1 when one is not, 2 when the list cannot be made.
fn engines_exit(action: &EnginesAction, settings: &Settings) -> ExitCode {
    match engines(action, settings) {
        Ok((lines, whole)) => {
            for line in lines {
                println!("{line}");
            }
            if whole {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            tracing::error!("engines: {e}");
            ExitCode::from(2)
        }
    }
}

/// `host-decode`: one photo to a PNG file, or one JSON line per photo of a list. 0 when every photo
/// was handled (a refusal in a sweep is a line, not a failure), 1 when a photo cannot be read or
/// written, and 1 for `--png` when the photo is refused.
fn host_decode_exit(args: &HostDecodeArgs, settings: &Settings) -> ExitCode {
    let done = match (&args.png, &args.sweep, &args.root) {
        (Some(paths), _, _) => host_png(&paths[0], &paths[1], settings.max_megapixels),
        (None, Some(list), Some(root)) => host_sweep(list, root, settings.max_megapixels),
        _ => Err("pass --png OUT FILE, or --sweep LIST --root DIR".to_owned()),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            tracing::error!("host-decode: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The upright frame of `file` written to `out` as an 8-bit RGB PNG with no colour profile.
fn host_png(
    out: &std::path::Path,
    file: &std::path::Path,
    max_megapixels: f64,
) -> Result<(), String> {
    let data = std::fs::read(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let admitted = host::admit_detailed(&data, max_megapixels)
        .map_err(|r| format!("refused as {} ({}): {}", r.status, r.reason, r.detail))?;
    let frame = host::decode(&data, admitted.scale)
        .map_err(|r| format!("refused as {} ({}): {}", r.status, r.reason, r.detail))?;
    let sink = std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(sink), frame.width, frame.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer
        .write_image_data(&frame.rgb)
        .map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())
}

/// One JSON line on stdout for each photo of `list`.
fn host_sweep(
    list: &std::path::Path,
    root: &std::path::Path,
    max_megapixels: f64,
) -> Result<(), String> {
    let names = std::fs::read_to_string(list).map_err(|e| format!("{}: {e}", list.display()))?;
    for name in names.lines().map(str::trim).filter(|n| !n.is_empty()) {
        let data = std::fs::read(root.join(name)).map_err(|e| format!("{name}: {e}"))?;
        println!("{}", sweep_line(name, &data, max_megapixels));
    }
    Ok(())
}

/// What the host route does with `data`: admission, then the decode, timed.
fn sweep_line(name: &str, data: &[u8], max_megapixels: f64) -> serde_json::Value {
    let started = std::time::Instant::now();
    let container = host::container_label(data);
    let outcome = host::admit_detailed(data, max_megapixels).and_then(|a| {
        let frame = host::decode(data, a.scale)?;
        if (frame.width, frame.height) != a.size {
            return Err("the frame is not the size the probe read".to_owned().into());
        }
        Ok(a)
    });
    let seconds = started.elapsed().as_secs_f64();
    match outcome {
        Ok(a) => serde_json::json!({
            "file": name, "status": "ok", "container": a.container, "width": a.size.0,
            "height": a.size.1, "need": a.need, "seconds": seconds, "reason": null,
        }),
        Err(r) => serde_json::json!({
            "file": name, "status": r.status, "container": container, "width": null,
            "height": null, "need": null, "seconds": seconds, "reason": r.reason,
        }),
    }
}

/// The store of derived files `OP_STORAGE_URL` names, built once; `None` when it is unset.
fn derived_store(settings: &Settings) -> Result<Option<Arc<DerivedStore>>, String> {
    DerivedStore::from_settings(
        &op_config::Env::from_process(),
        settings.landing_root.as_deref(),
        settings.source_root.as_deref(),
    )
}

/// The door of this process, the port it publishes beside the inner one, and the task layer behind it.
struct Doorway {
    door: Door,
    published: Option<Published>,
    vision: Arc<Vision>,
    /// The scratch folder of the clips, until something looks at them.
    spool: Option<ClipSpool>,
}

impl Doorway {
    /// Listens on `port` and on the published port, where the door allows it.
    async fn listen(&self, port: u16) -> std::io::Result<Ports> {
        let address = self.door.address();
        let mut ports = Ports::inner(TcpListener::bind((address, port)).await?);
        if let Some(published) = &self.published {
            ports.published = Some(PublishedListener {
                listener: TcpListener::bind((address, published.port)).await?,
                tls: published.tls.clone(),
            });
            tracing::info!(
                "published port {} ({})",
                published.port,
                if published.tls.is_some() {
                    "TLS"
                } else {
                    "no TLS: on this host's loopback only"
                }
            );
        }
        Ok(ports)
    }
}

/// The serving command: the engine with the pipeline `args` names.
async fn serving(settings: Settings, args: Args) -> Result<ExitCode, Box<dyn std::error::Error>> {
    // first: a SIGHUP during a model load of minutes would end the process
    let hangup = Hangup::catch()?;
    let metrics = Metrics::new();
    let DoorSettings {
        clients_file,
        published,
    } = DoorSettings::from_env()?;
    let door = Door::open(clients_file, &metrics.door)?;
    hangup.watch(door.clone(), reload::EVERY);
    // before the pipeline: a wrong setting ends the start, not the first call
    let process = |name: &str| std::env::var(name).ok();
    let vision = Vision::from_settings(&settings, &process)?;
    let mut doorway = Doorway {
        door,
        published,
        vision: Arc::new(vision),
        spool: ClipSpool::from_settings(&process)?,
    };
    if matches!(args.pipeline, Some(PipelineChoice::Gpu)) {
        return run_gpu(settings, metrics, doorway).await;
    }
    let mut stub = StubPipeline::new(args.stub_not_ready_file)
        .with_roots(read_roots(&settings)?)
        .with_store(derived_store(&settings)?);
    if let Some(dir) = &settings.native.model_dir {
        let repository = stub_repository(dir, &settings.native.preload, &metrics.models)?;
        stub = stub.with_repository(Arc::new(repository));
    }
    if let Some(mode_file) = args.stub_mode_file {
        stub = stub.with_mode_file(mode_file);
    }
    if args.stub_decode {
        stub = stub.with_decode();
    }
    let looks = || Arc::new(StubClips::new(settings.native.model_dir.clone()));
    let masks = doorway.vision.segmenter().map(|_| StubMasks::desk());
    let beside = Beside {
        desk: doorway.spool.take().map(|spool| Desk::new(looks(), spool)),
        masks,
        ..Beside::default()
    };
    run(settings, metrics, doorway, Arc::new(stub), beside).await
}

/// The GPU pipeline: waits out the back-off of the last failed run, starts, and serves. A start that is
/// refused is written to the restart record with its reason (`restart.rs`) before the process exits.
async fn run_gpu(
    settings: Settings,
    metrics: Arc<Metrics>,
    mut doorway: Doorway,
) -> Result<ExitCode, Box<dyn std::error::Error>> {
    let ledger = Ledger::at(restart::RECORD_PATH);
    if wait_out_backoff(&settings, &doorway, &ledger).await? == Held::Stopped {
        return Ok(ExitCode::SUCCESS);
    }
    let store = derived_store(&settings)?;
    // before the pipeline: its ledger books the segmenter from the first model it loads
    let segmenter = doorway.vision.segmenter();
    let segmenter = segmenter.map(|address| RemoteMasks::connect(address, Polling::default()));
    let segmenter = segmenter.transpose()?.map(Arc::new);
    let beside = segmenter.clone().map(|remote| remote as Arc<dyn SideCar>);
    let pipeline = match GpuPipeline::start_beside(&settings, Arc::clone(&metrics), store, beside) {
        Ok(pipeline) => Arc::new(pipeline),
        Err(refusal) => {
            ledger.record(&refusal, restart::now_unix());
            return Err(refusal.into());
        }
    };
    let video = video::spawn(&settings, &pipeline, &metrics.video, &doorway.door).await?;
    let spool = doorway.spool.take();
    let desk = spool.and_then(|spool| {
        let serving = VideoClips::serving(spool.root());
        let service =
            video::for_clips(&settings, &pipeline, serving, video.as_ref(), &doorway.door);
        clip_desk(service, spool)
    });
    let beside = Beside {
        video,
        desk,
        masks: segmenter.map(|segmenter| MaskDesk::new(segmenter)),
        ledger: Some(ledger),
    };
    run(settings, metrics, doorway, pipeline, beside).await
}

/// The desk of the clips on the card. Where it cannot start, the engine serves everything else and its
/// `Capabilities` say that it takes no clips.
fn clip_desk(service: Result<VideoService, String>, spool: ClipSpool) -> Option<Desk> {
    match service {
        Ok(service) => Some(Desk::new(Arc::new(VideoClips::new(service)), spool)),
        Err(why) => {
            tracing::error!("OP_FRAME_ENGINE_CLIPS: this engine takes no clips: {why}");
            None
        }
    }
}

/// What runs beside the photos of a serving engine.
#[derive(Default)]
struct Beside {
    /// The product's video service, where it has a port.
    video: Option<VideoTask>,
    /// The clips of the task layer, where the engine takes any.
    desk: Option<Desk>,
    /// The masks of the task layer, where the engine has a segmenter.
    masks: Option<MaskDesk>,
    /// The restart record (`restart.rs`).
    ledger: Option<Ledger>,
}

/// Waits until no clip and no video runs any more: the card is closed after it.
async fn drained(desk: Option<Arc<Desk>>, video: Option<VideoTask>) {
    if let Some(desk) = desk {
        desk.finished().await;
    }
    if let Some(video) = video {
        video.finished().await;
    }
}

/// Clears the restart record once the run has stayed up for [`restart::HEALTHY_AFTER`]; the task is
/// aborted when the run ends sooner.
fn forget_failures_when_healthy(ledger: Option<Ledger>) -> Option<tokio::task::JoinHandle<()>> {
    ledger.map(|ledger| {
        tokio::spawn(async move {
            tokio::time::sleep(restart::HEALTHY_AFTER).await;
            ledger.clear();
        })
    })
}

/// Writes how the run ended to the restart record: a lost CUDA context is a failure, a stop is not.
fn note_end(ledger: Option<&Ledger>, lost: bool) {
    let Some(ledger) = ledger else { return };
    if lost {
        ledger.record("the CUDA context was lost", restart::now_unix());
    } else {
        ledger.clear();
    }
}

/// What the front admits and how long it answers, from the settings.
fn front_config(settings: &Settings) -> FrontConfig {
    FrontConfig {
        max_in_flight: settings.max_in_flight,
        request_deadline_seconds: settings.request_deadline_seconds,
    }
}

/// The gRPC server's message size and drain time, from the settings.
fn serve_config(settings: &Settings) -> ServeConfig {
    ServeConfig {
        max_message_mib: settings.max_message_mib,
        drain: Duration::from_secs_f64(settings.drain_seconds),
        keepalive: Keepalive::default(),
    }
}

/// After a failed run, waits what is left of its back-off (`restart.rs`) before the pipeline starts,
/// serving the refusal that says why on the engine's port meanwhile. `Stopped` when the container is
/// being stopped.
async fn wait_out_backoff(
    settings: &Settings,
    doorway: &Doorway,
    ledger: &Ledger,
) -> Result<Held, Box<dyn std::error::Error>> {
    let Some(failure) = ledger.last() else {
        return Ok(Held::Elapsed);
    };
    let wait = failure.remaining(restart::now_unix());
    if wait.is_zero() {
        return Ok(Held::Elapsed);
    }
    tracing::warn!(
        "failed run {} in a row ({}): waiting {} s before the next start",
        failure.count,
        failure.reason,
        wait.as_secs()
    );
    Ok(refused::hold(
        doorway.listen(settings.port).await?,
        &doorway.door,
        Arc::clone(&doorway.vision),
        front_config(settings),
        serve_config(settings),
        &failure.reason,
        wait,
    )
    .await?)
}

/// Serves until SIGTERM or SIGINT (exit 0) or a lost CUDA context (exit 1). The videos and the clips that
/// run `beside` the photos drain on the same signal and the card is closed after. A lost context is
/// written to the restart record, and a run that stays up for ten minutes, or stops cleanly, clears it.
async fn run<P: Pipeline>(
    settings: Settings,
    metrics: Arc<Metrics>,
    doorway: Doorway,
    pipeline: Arc<P>,
    beside: Beside,
) -> Result<ExitCode, Box<dyn std::error::Error>> {
    let Beside {
        video,
        desk,
        masks,
        ledger,
    } = beside;
    let desk = desk.map(Arc::new);
    let scrape = TcpListener::bind(("0.0.0.0", settings.metrics_port)).await?;
    let ports = doorway.listen(settings.port).await?;
    let mut term = signal(SignalKind::terminate())?;
    let mut int = signal(SignalKind::interrupt())?;
    let (stop_metrics, metrics_stopped) = tokio::sync::oneshot::channel::<()>();
    let needs = settings.native.model_dir.clone().map(|root| {
        Arc::new(needed::NeedsSource {
            root,
            settings: settings.native.clone(),
        })
    });
    let metrics_server = tokio::spawn(metrics::serve(scrape, Arc::clone(&metrics), needs, async {
        let _ = metrics_stopped.await;
    }));
    let config = front_config(&settings);
    let healthy = forget_failures_when_healthy(ledger.clone());
    let (front, handle) = match pipeline.repository() {
        Some(repository) => Front::with_repository(
            Arc::clone(&pipeline),
            Arc::clone(&metrics),
            config,
            repository,
        ),
        None => Front::new(Arc::clone(&pipeline), Arc::clone(&metrics), config),
    };
    let front = front
        .with_vision(Arc::clone(&doorway.vision))
        .with_clips(desk.clone())
        .with_masks(masks.map(Arc::new));
    // the health tick and the signals both end the serving: one stop for the front
    let (stop, stopped) = tokio::sync::oneshot::channel::<bool>();
    let tick = tokio::spawn({
        let pipeline = Arc::clone(&pipeline);
        let every = Duration::from_secs_f64(settings.health_seconds);
        async move {
            let ended = health::run(&*pipeline, every, std::future::pending()).await;
            let _ = stop.send(ended == health::Ended::ContextLost);
        }
    });
    tracing::info!(
        "frame engine serving on {} (metrics {})",
        settings.port,
        settings.metrics_port
    );
    let lost = std::cell::Cell::new(false);
    let shutdown = async {
        tokio::select! {
            _ = term.recv() => {}
            _ = int.recv() => {}
            ended = stopped => lost.set(ended.unwrap_or(false)),
        }
    };
    let config = serve_config(&settings);
    serve(ports, &doorway.door, front, handle, config, shutdown).await?;
    healthy.iter().for_each(tokio::task::JoinHandle::abort);
    drained(desk, video).await;
    tick.abort();
    // the tick holds the pipeline: wait for its end so the close below can own it
    let _ = tick.await;
    let _ = stop_metrics.send(());
    let _ = metrics_server.await;
    note_end(ledger.as_ref(), lost.get());
    if lost.get() {
        tracing::error!("stopped after a lost CUDA context: exiting 1 for a restart");
        return Ok(ExitCode::FAILURE);
    }
    match Arc::try_unwrap(pipeline) {
        Ok(pipeline) => pipeline.close().await,
        Err(_) => {
            tracing::warn!("the pipeline is still held: what it holds is left to process exit");
        }
    }
    tracing::info!("stopped");
    Ok(ExitCode::SUCCESS)
}
