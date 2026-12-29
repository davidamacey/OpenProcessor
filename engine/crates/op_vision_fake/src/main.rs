//! `op-vision-fake`: the fake engine on one address, until Ctrl-C.
//!
//! A secret is read from a file, never from the command line, which other users of the host can
//! read.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

use clap::Parser;
use op_vision_fake::{ClientConfig, DEMO_KEY, DEMO_KEY_BYTES, FakeConfig, serve};
use op_vision_proto::metadata::QueueClass;
use tokio::net::TcpListener;

/// A fake engine of `op.vision.v1beta1`, for an app's own tests.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// The address to listen on.
    #[arg(long, default_value = "127.0.0.1:50071")]
    listen: SocketAddr,
    /// A caller: its name, the file that holds its secret and its most urgent queue class.
    #[arg(long = "client", value_name = "NAME:SECRET_FILE[:MAX_CLASS]")]
    clients: Vec<String>,
    /// Take a box in a prompt of `SegmentPrompt`. Without it a box is refused, as by the engine's
    /// first model, and the capabilities say so.
    #[arg(long)]
    prompt_boxes: bool,
}

#[derive(Debug, thiserror::Error)]
enum StartError {
    #[error("no client is configured and {0} is not a loopback address")]
    OpenWithoutClients(SocketAddr),
    #[error("a --client is NAME:SECRET_FILE[:MAX_CLASS], not `{0}`")]
    ClientSpec(String),
    #[error("the secret file {path}: {source}")]
    SecretFile {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("the secret file {0} is empty")]
    EmptySecret(PathBuf),
    #[error("cannot listen on {address}: {source}")]
    Listen {
        address: SocketAddr,
        source: std::io::Error,
    },
    #[error("serving failed: {0}")]
    Serve(#[from] tonic::transport::Error),
}

fn client(spec: &str) -> Result<ClientConfig, StartError> {
    let malformed = || StartError::ClientSpec(spec.to_owned());
    let (name, rest) = spec.split_once(':').ok_or_else(malformed)?;
    let (path, class) = match rest.rsplit_once(':') {
        Some((path, class)) => (path, QueueClass::from_str(class).map_err(|_| malformed())?),
        None => (rest, QueueClass::Bulk),
    };
    if name.is_empty() || path.is_empty() {
        return Err(malformed());
    }
    let path = PathBuf::from(path);
    let secret = std::fs::read_to_string(&path).map_err(|source| StartError::SecretFile {
        path: path.clone(),
        source,
    })?;
    let secret = secret.trim_end_matches(['\n', '\r']);
    if secret.is_empty() {
        return Err(StartError::EmptySecret(path));
    }
    let mut client = ClientConfig::new(name, secret);
    client.max_class = class;
    Ok(client)
}

async fn run(args: Args) -> Result<(), StartError> {
    if args.clients.is_empty() && !args.listen.ip().is_loopback() {
        return Err(StartError::OpenWithoutClients(args.listen));
    }
    let clients = args
        .clients
        .iter()
        .map(|spec| client(spec))
        .collect::<Result<Vec<_>, _>>()?;
    let listen = |source| StartError::Listen {
        address: args.listen,
        source,
    };
    let listener = TcpListener::bind(args.listen).await.map_err(listen)?;
    let address = listener.local_addr().map_err(listen)?;
    println!("listening on {address}; the file {DEMO_KEY} has {DEMO_KEY_BYTES} bytes");
    let interrupted = async {
        // Without the signal the fake runs until it is killed.
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    let mut config = FakeConfig::new(clients);
    config.limits.max_prompt_boxes = i32::from(args.prompt_boxes);
    serve(config, listener, interrupted).await?;
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    match run(Args::parse()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("op-vision-fake: {error}");
            ExitCode::FAILURE
        }
    }
}
