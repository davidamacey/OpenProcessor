//! Photo metadata and the duplicate hash: the `imohash` port, the ExifTool `-stay_open` pool by
//! path, the capture field mapping and the oriented size of a picture. The fast path (plan 18, M16) is not here.
#![forbid(unsafe_code)]

pub mod capture;
pub mod dimensions;
pub mod exiftool;
pub mod imohash;
pub mod motion_photo;
pub mod preview;
mod pytext;
pub mod sidecar;
pub mod tracks;
