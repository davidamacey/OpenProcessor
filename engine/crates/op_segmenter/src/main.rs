//! The `op-segmenter` binary: serves by default; `health` is the container's health check.
#![forbid(unsafe_code)]

use std::error::Error;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, Subcommand};
use op_config::Env;
use op_segment::{Sam3Config, SegmentModel, Segmenter};
use op_segmenter::grpc::MaskService;
use op_segmenter::routes::{App, router};
use op_segmenter::serve::{SHUTDOWN_GRACE, Stopped, serve, serve_grpc, stop_signal};
use op_segmenter::settings::{Settings, start};
use op_segmenter::{QUEUE_CAPACITY, probe};
use tokio::net::TcpListener;
use tokio::sync::watch;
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

fn run_service(settings: &Settings) -> Result<(), Box<dyn Error>> {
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
        let model: Arc<dyn Segmenter> = Arc::new(SegmentModel::start_sam3(Sam3Config {
            dir: settings.model_dir.clone(),
            precision: settings.precision,
            queue_capacity: QUEUE_CAPACITY,
        })?);
        // one signal for both servers: it is given by dropping the sender
        let (running, stopping) = watch::channel(());
        tokio::spawn(async move {
            stop.await;
            drop(running);
        });
        let stopped = || {
            let mut stopping = stopping.clone();
            async move {
                let _ = stopping.changed().await;
            }
        };
        let app = router(App::new(Arc::clone(&model)));
        let http = serve(listener, app, stopped(), SHUTDOWN_GRACE);
        let grpc = serve_grpc(
            grpc_listener,
            MaskService::server(model),
            stopped(),
            SHUTDOWN_GRACE,
        );
        // an error of either ends the process
        let ended: (Stopped, Stopped) = tokio::try_join!(
            async { http.await.map_err(Box::<dyn Error>::from) },
            async { grpc.await.map_err(Box::<dyn Error>::from) },
        )?;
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
