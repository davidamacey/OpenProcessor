//! The internal photo-path calls (`INTERFACE.md` section 3) and the front's own metrics, served on
//! the internal listener only:
//! Python sends keys and Rust reads, hashes and keeps the files. One module per call, each adding
//! its own route to [`router`]. [`items`] holds what every call shares and [`wire`] the item error.

pub mod adopt_upload;
pub mod capture;
pub mod fingerprint;
pub mod forget_derived;
pub mod forget_originals;
pub mod items;
pub mod keep;
pub mod land;
pub mod land_copy;
pub mod link_originals;
pub mod motion_photo;
pub mod originals_present;
pub mod quarantine;
pub mod raw_preview;
pub mod sidecar;
pub mod tracks;
pub mod wire;

use axum::Router;

use crate::health;
use crate::routes::get_only;
use crate::state::AppState;

/// The routes of the internal listener. Each call adds one `.merge(...)` line here.
pub fn router(state: &AppState) -> Router {
    Router::<AppState>::new()
        .merge(adopt_upload::route())
        .merge(capture::routes())
        .merge(fingerprint::routes())
        .merge(forget_derived::route())
        .merge(forget_originals::route())
        .merge(keep::route())
        .merge(land::route())
        .merge(land_copy::route())
        .merge(link_originals::route())
        .merge(motion_photo::routes())
        .merge(originals_present::route())
        .merge(quarantine::routes())
        .merge(raw_preview::routes())
        .merge(sidecar::routes())
        .merge(tracks::routes())
        .route(health::FRONT_METRICS_PATH, get_only(health::metrics))
        .with_state(state.clone())
}
