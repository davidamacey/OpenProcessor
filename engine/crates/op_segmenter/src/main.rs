//! The `op-segmenter` binary: serves by default; `health` is the container's health check.
#![forbid(unsafe_code)]

use std::error::Error;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use op_config::Env;
use op_segment::{Card, CardFacts, OnDemand, Sam3Config, SegmentError, SegmentModel};
use op_segmenter::card::{CardError, NoCard, NvmlCard};
use op_segmenter::serve::{SHUTDOWN_GRACE, Stopped, log_panics_by_place, serve_model, stop_signal};
use op_segmenter::settings::{LoadMode, Settings, start};
use op_segmenter::{QUEUE_CAPACITY, probe};
use tokio::net::TcpListener;
use tracing::level_filters::LevelFilter;

#[derive(Debug, Parser)]
#[command(version, about = "The OpenProcessor segmenter (SAM 3)")]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Serve (the default).
    Serve,
    /// Exit 0 when the segmenter on this machine is up with its model loaded.
    Health {
        /// Seconds to wait for the answer.
        #[arg(long, default_value_t = 5)]
        timeout_s: u64,
    },
}

fn init_logging(level: LevelFilter) {
    tracing_subscriber::fmt()
        .json()
        .flatten_event(true)
        .with_current_span(false)
        .with_span_list(false)
        .with_max_level(level)
        .with_writer(std::io::stderr)
        .init();
}

/// The model as the settings say, loading now or waiting to be needed, on the card `opened` reads.
fn start_model(
    settings: &Settings,
    opened: Result<NvmlCard, CardError>,
) -> Result<SegmentModel, SegmentError> {
    let config = Sam3Config {
        dir: settings.model_dir.clone(),
        precision: settings.precision,
        queue_capacity: QUEUE_CAPACITY,
    };
    let (uuid, card, fault): (String, Arc<dyn Card>, _) = match opened {
        Ok(card) => (card.uuid().to_owned(), Arc::new(card), None),
        Err(why) => {
            tracing::warn!("{why}");
            (String::new(), Arc::new(NoCard), Some(why))
        }
    };
    let facts = CardFacts {
        uuid,
        need_bytes: settings.need_bytes,
    };
    let model = match settings.load {
        LoadMode::Start => SegmentModel::start_sam3(config)?,
        LoadMode::OnDemand => SegmentModel::start_sam3_on_demand(
            config,
            OnDemand {
                card,
                // without the card's free memory a load cannot be guarded
                fault: fault.map(|why| format!("SAM 3 cannot be loaded on demand: {why}")),
                need_bytes: settings.need_bytes,
                idle_unload: settings.idle_unload,
                clock: Arc::new(Instant::now),
            },
        )?,
    };
    Ok(model.with_card(facts))
}

fn run_service(settings: &Settings) -> Result<(), Box<dyn Error>> {
    // NVML's calls block: it is opened before there is an async worker
    let card = NvmlCard::open(settings.visible_devices.as_deref());
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let stop = stop_signal()?;
        let listener = TcpListener::bind(settings.listen).await?;
        let grpc_listener = TcpListener::bind(settings.grpc_listen).await?;
        tracing::info!(
            listen = %listener.local_addr()?,
            grpc = %grpc_listener.local_addr()?,
            "the segmenter is listening"
        );
        let model = start_model(settings, card)?;
        let ended = Box::pin(serve_model(
            model,
            listener,
            grpc_listener,
            stop,
            SHUTDOWN_GRACE,
        ))
        .await?;
        if ended == (Stopped::Drained, Stopped::Drained) {
            tracing::info!("stopped, every request finished");
        } else {
            tracing::warn!("stopped, requests still open were cut");
        }
        Ok(())
    })
}

fn main() -> ExitCode {
    let args = Args::parse();
    let env = Env::from_process();
    let outcome: Result<(), Box<dyn Error>> = match args.command {
        Some(Command::Health { timeout_s }) => {
            probe::run(&env, Duration::from_secs(timeout_s)).map_err(Into::into)
        }
        Some(Command::Serve) | None => match start(&env) {
            Ok(settings) => {
                init_logging(settings.log_level);
                log_panics_by_place();
                run_service(&settings)
            }
            Err(refusal) => {
                init_logging(LevelFilter::INFO);
                Err(refusal.into())
            }
        },
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            if tracing::dispatcher::has_been_set() {
                tracing::error!("{failure}");
            } else {
                eprintln!("{failure}");
            }
            ExitCode::FAILURE
        }
    }
}
