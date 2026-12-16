//! The wire types of the cover read (`POST {L}/phone/photos/redaction`), named and shaped as the
//! models of `src/schemas/curation/phone_covers.py`: what to draw over the thumbnails of a grid,
//! asked for the photos of the visible cells because the sync feed carries no boxes. Every model
//! refuses unknown fields, as the rest of the phone's request and answer types do; the contract
//! test compares each with the generated contract.

use serde::{Deserialize, Serialize};

use crate::wire_detail::RedactBox;

/// The most photos one cover read names; the server answers 422 above it.
#[cfg(any(test, feature = "test-support"))]
pub const MAX_COVER_IDS: usize = 200;

/// What the phone posts to `POST .../phone/photos/redaction` (1 to `MAX_COVER_IDS` ids).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PhoneCoverRequest {
    /// The wire ids of the photos of the visible cells.
    pub image_ids: Vec<String>,
}

/// What to draw over one photo's thumbnail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PhoneCover {
    /// The photo asked about, as it was sent.
    pub image_id: String,
    /// The boxes to blur or cover; empty under `show`.
    pub redact: Vec<RedactBox>,
    /// True while the analysis that finds the boxes has not settled, or the photo is out of the
    /// phone's view: draw a placeholder, never the picture.
    pub redact_pending: bool,
}

/// The answer: one entry per distinct id asked, in the order first asked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PhoneCoverAnswer {
    /// The covers.
    pub items: Vec<PhoneCover>,
}
