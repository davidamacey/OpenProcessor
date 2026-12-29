//! The health tick (`_health` in `frame_engine/__main__.py`): every `OP_FRAME_ENGINE_HEALTH_SECONDS`,
//! and at once after a failed model call, the pipeline is probed (the context, the card's gauges),
//! so readiness follows the engine's state without traffic. A lost CUDA context ends the tick, and with it the process: a lost context does not recover, the
//! restart policy starts a fresh one.
//!
//! [`probe`] is the other side, for `op-frame-engine health` (the container's health check): it
//! asks a running engine `ModelReady` for the model `frame_engine`, as the API does before every
//! photo under the ingest load profile. [`check`] gives it a client of the clients file to sign in as.

use std::future::Future;
use std::path::Path;
use std::time::Duration;

use op_vision_proto::metadata::{
    AUTHORIZATION_KEY, BEARER_PREFIX, CLIENT_KEY, QUEUE_CLASS_KEY, QueueClass,
};
use op_vision_server::clients::Clients;
use tonic::Request;
use tonic::metadata::MetadataValue;
use tonic::transport::{Channel, Endpoint};

use crate::pipeline::Pipeline;
use crate::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use crate::proto::{ModelReadyRequest, ServerLiveRequest};
use crate::wire::contract::contract;

/// Why the tick ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ended {
    /// `stop` completed.
    Stopped,
    /// The pipeline reports a lost CUDA context.
    ContextLost,
}

/// Probes `pipeline` until `stop` completes or its context is lost.
pub async fn run<P: Pipeline>(
    pipeline: &P,
    every: Duration,
    stop: impl Future<Output = ()>,
) -> Ended {
    tokio::pin!(stop);
    loop {
        if pipeline.lost() {
            return Ended::ContextLost;
        }
        pipeline.check().await;
        tokio::select! {
            () = &mut stop => return Ended::Stopped,
            () = pipeline.wake().notified() => {}
            () = tokio::time::sleep(every) => {}
        }
    }
}

/// The container's health check: whether the engine on `port` says it is ready, asked as a client of
/// `clients_file` in the class every client may ask for.
///
/// A file that cannot be used does not fail the check by itself. The engine goes on with the clients it
/// had, and a check that failed would have a healthy engine killed for a typing mistake; the call that
/// needs no secret then says whether the process lives, and the log says what is wrong.
///
/// # Errors
///
/// As [`probe`].
pub async fn check(
    port: u16,
    timeout: Duration,
    clients_file: Option<&Path>,
) -> Result<bool, String> {
    match clients_file.map(Clients::from_file).transpose() {
        Ok(clients) => {
            let sign_in = clients.as_ref().and_then(Clients::health_secret);
            probe(port, timeout, sign_in).await
        }
        Err(e) => {
            tracing::error!("the health check cannot sign in, so it asks only for life: {e}");
            let answer = connect(port, timeout)
                .await?
                .server_live(ServerLiveRequest {})
                .await
                .map_err(|e| format!("ServerLive: {e}"))?;
            Ok(answer.into_inner().live)
        }
    }
}

async fn connect(
    port: u16,
    timeout: Duration,
) -> Result<GrpcInferenceServiceClient<Channel>, String> {
    Endpoint::from_shared(format!("http://127.0.0.1:{port}"))
        .map_err(|e| e.to_string())?
        .connect_timeout(timeout)
        .timeout(timeout)
        .connect()
        .await
        .map(GrpcInferenceServiceClient::new)
        .map_err(|e| format!("no engine on port {port}: {e}"))
}

/// Whether the engine listening on `127.0.0.1:port` answers `ModelReady` true, within `timeout`
/// for the connection and again for the call. `sign_in` is a client's name and secret; an engine on
/// loopback without a clients file needs none.
///
/// # Errors
///
/// The engine cannot be reached on the port within `timeout`, or the `ModelReady` call fails.
pub async fn probe(
    port: u16,
    timeout: Duration,
    sign_in: Option<(&str, &str)>,
) -> Result<bool, String> {
    let model = &contract().model;
    let mut request = Request::new(ModelReadyRequest {
        name: model.name.clone(),
        version: model.version.clone(),
    });
    if let Some((name, secret)) = sign_in {
        // the parse error is not shown: it would be the secret's
        let ascii = |value: String| {
            MetadataValue::try_from(value)
                .map_err(|_| "the client of the health check cannot be sent as metadata".to_owned())
        };
        let mut bearer = ascii(format!("{BEARER_PREFIX}{secret}"))?;
        bearer.set_sensitive(true);
        let metadata = request.metadata_mut();
        metadata.insert(AUTHORIZATION_KEY, bearer);
        metadata.insert(CLIENT_KEY, ascii(name.to_owned())?);
        metadata.insert(
            QUEUE_CLASS_KEY,
            MetadataValue::from_static(QueueClass::Backfill.as_str()),
        );
    }
    let answer = connect(port, timeout)
        .await?
        .model_ready(request)
        .await
        .map_err(|e| format!("ModelReady: {e}"))?;
    Ok(answer.into_inner().ready)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    use tokio::sync::Notify;

    use super::*;
    use crate::pipeline::{Photo, PhotoAnswer, PipelineError};

    #[derive(Default)]
    struct Probed {
        checks: AtomicU32,
        lost: AtomicBool,
        wake: Notify,
    }

    impl Pipeline for Probed {
        fn ready(&self) -> bool {
            true
        }
        fn lost(&self) -> bool {
            self.lost.load(Ordering::SeqCst)
        }
        fn wake(&self) -> &Notify {
            &self.wake
        }
        async fn check(&self) {
            self.checks.fetch_add(1, Ordering::SeqCst);
        }
        async fn process(&self, _: Photo) -> Result<PhotoAnswer, PipelineError> {
            Err(PipelineError::Engine("no photos here".into()))
        }
    }

    // the clock of the test, not the host's: a busy host counted two probes where a quiet one counts four
    #[tokio::test(start_paused = true)]
    async fn it_probes_on_its_period_and_at_once_when_woken() {
        let p = Arc::new(Probed::default());
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let tick = tokio::spawn({
            let p = Arc::clone(&p);
            async move {
                run(&*p, Duration::from_millis(40), async {
                    let _ = stopped.await;
                })
                .await
            }
        });
        tokio::time::sleep(Duration::from_millis(130)).await;
        assert_eq!(
            p.checks.load(Ordering::SeqCst),
            4,
            "at 0, 40, 80 and 120 ms"
        );
        p.wake.notify_one();
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert_eq!(
            p.checks.load(Ordering::SeqCst),
            5,
            "a woken tick does not wait out its period"
        );
        stop.send(()).expect("stop");
        assert_eq!(tick.await.expect("joined"), Ended::Stopped);
    }

    #[tokio::test]
    async fn a_lost_context_ends_the_tick() {
        let p = Probed::default();
        p.lost.store(true, Ordering::SeqCst);
        let ended = run(&p, Duration::from_secs(60), std::future::pending()).await;
        assert_eq!(ended, Ended::ContextLost);
        assert_eq!(p.checks.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn the_probe_fails_when_no_engine_listens() {
        let free = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = free.local_addr().expect("addr").port();
        drop(free);
        let answer = probe(port, Duration::from_millis(500), None).await;
        assert!(answer.expect_err("nothing there").contains("no engine"));
    }
}
