//! The front of the API: router assembly, middleware, error shapes, health, metrics and the
//! forwarder, with one module per route family.
//!
//! The front listens on the API's port. It answers the routes Rust owns ([`routes`]) and forwards
//! every other request to the Python API ([`forward`]) unchanged, so the person sees the API they
//! had. It also serves the internal photo-path calls ([`photo_path`]) on a second listener that is
//! never published. [`build`] makes both routers; [`serve`] runs one.
#![forbid(unsafe_code)]

pub mod cors;
pub mod errors;
pub mod forward;
pub mod health;
pub mod metrics;
pub mod middleware;
pub mod photo_path;
pub mod routes;
pub mod serve;
pub mod settings;
pub mod state;
pub mod upload;

use axum::Router;
use futures_util::future::BoxFuture;

use crate::settings::ApiSettings;
use crate::state::AppState;
pub use crate::state::BuildError;

/// The two routers of the front and what to run when it stops.
pub struct Front {
    /// The public listener: the probes, the routes Rust owns and the forwarder.
    pub public: Router,
    /// The internal listener: the photo-path calls. Never published.
    pub internal: Router,
    /// Shutdown work to await after both listeners have drained (the ExifTool pool, and what
    /// later lanes add).
    pub on_stop: Vec<BoxFuture<'static, ()>>,
}

/// The front: the public router (the probes with their CORS rule, the routes Rust owns, the
/// forwarder for everything else behind the concurrency limit, and the layers every request
/// passes, [`middleware`]) and the internal router.
///
/// # Errors
///
/// [`BuildError`] when the store or ExifTool cannot be started, or the landing folder is not
/// inside a local store (see [`AppState::new`]).
pub async fn build(settings: &ApiSettings) -> Result<Front, BuildError> {
    let state = AppState::new(settings).await?;
    let origins = cors::origin_pattern().map_err(BuildError::Cors)?;
    let owned = |routes: Router<AppState>| {
        middleware::observe(
            routes.layer(axum::middleware::from_fn_with_state(
                origins.clone(),
                cors::on_owned_routes,
            )),
            &state,
        )
    };
    let probes = owned(routes::probes());
    let upload::UploadMount {
        router: uploads,
        on_stop: upload_stop,
    } = upload::mount(&state, &settings.upload);
    let uploads = owned(uploads);
    let limited = middleware::limit(
        Router::new()
            .fallback(forward::handler)
            .layer(axum::middleware::from_fn(routes::refuse_internal)),
        &state,
        settings.concurrency_limit,
    );
    let public = probes
        .merge(uploads)
        .merge(limited)
        .with_state(state.clone());
    let public = middleware::maintenance::apply(
        public,
        &middleware::maintenance::Gate::new(&settings.maintenance),
    );
    let internal = photo_path::router(&state);
    let pool = std::sync::Arc::clone(&state.exiftool);
    let tracks_pool = std::sync::Arc::clone(&state.tracks_pool);
    Ok(Front {
        public: middleware::common(public, &origins),
        internal: middleware::common(internal, &origins),
        on_stop: vec![
            Box::pin(async move {
                pool.close().await;
                tracks_pool.close().await;
            }),
            upload_stop,
        ],
    })
}
