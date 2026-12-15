//! Photo metadata and the duplicate hash: the `imohash` port, the ExifTool `-stay_open` pool by
//! path, the capture field mapping, the oriented size of a picture and the size a camera RAW develops to
//! (LibRaw, headers only). The fast path (plan 18, M16) is not here.
#![deny(unsafe_code)]

pub mod capture;
pub mod dimensions;
pub mod exiftool;
pub mod imohash;
pub mod motion_photo;
pub mod preview;
mod pytext;
#[expect(
    unsafe_code,
    reason = "the headers of a camera RAW are read through LibRaw's C API (plan 08 section 4.7); every call has a SAFETY note"
)]
pub mod raw_size;
pub mod sidecar;
pub mod tracks;
