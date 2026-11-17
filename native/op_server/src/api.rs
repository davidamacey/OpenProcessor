//! The `api` role: the front on the API's port and on the internal port.

use std::error::Error;

use op_api::serve::{ServeConfig, Stopped, serve, stop_signal};
use op_api::settings::ApiSettings;
use op_config::Env;
use op_config::retired::reject_retired_env;
use tokio::net::TcpListener;

/// Refuse retired settings, read the front's settings, bind both listeners and serve until
/// SIGTERM or SIGINT, then run the front's shutdown work.
pub fn run(env: &Env) -> Result<(), Box<dyn Error>> {
    reject_retired_env(env)?;
    let settings = ApiSettings::from_env(env)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        // two futures, one per listener: tokio delivers a signal to every listener of it
        let stop_public = stop_signal()?;
        let stop_internal = stop_signal()?;
        let front = op_api::build(&settings).await?;
        let public = TcpListener::bind(settings.listen).await?;
        let internal = TcpListener::bind(settings.internal_listen).await?;
        tracing::info!(
            listen = %public.local_addr()?,
            internal = %internal.local_addr()?,
            upstream = %settings.upstream.authority,
            "the front is serving"
        );
        let config = ServeConfig {
            keep_alive: settings.keep_alive,
            shutdown_grace: settings.shutdown_grace,
            max_connections: settings.max_connections,
        };
        let internal_task = tokio::spawn(serve(internal, front.internal, config, stop_internal));
        let public_end = serve(public, front.public, config, stop_public).await;
        let internal_end = internal_task.await?;
        for (listener, end) in [("public", public_end), ("internal", internal_end)] {
            match end {
                Stopped::Drained => tracing::info!(listener, "stopped, every connection finished"),
                Stopped::GraceExpired { open } => {
                    tracing::warn!(listener, open, "stopped, connections still open were cut");
                }
            }
        }
        for work in front.on_stop {
            work.await;
        }
        Ok(())
    })
}
