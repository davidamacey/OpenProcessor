//! Where a photo's frame comes from, decided before any budget is reserved
//! (`FrameEngine._source`): the GPU route (nvJPEG, then the orientation on the card) or the host
//! route (`crate::host`: decoded upright on the decode lane's CPU and uploaded), with the bytes the
//! frame holds and the `decode_route` the answer reports.

use bytes::Bytes;

use super::budget;
use crate::host;
use crate::jpeg_header::{Decoder, Route, oriented_size};
use crate::scale::Scale;

/// How the decode lane makes the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// nvJPEG, then the EXIF tag applied on the card. A photo nvJPEG refuses as `decoder` is decoded
    /// on the host instead; its `decode_route` still says `gpu`.
    Gpu {
        /// The header's EXIF orientation.
        orientation: u32,
    },
    /// Decoded upright on the host (`host::decode_checked`) at `scale`, then copied to the card.
    Host {
        /// The decode scale: one for a photo at or under the cap.
        scale: Scale,
    },
}

/// One photo's decode, as decided from its header.
#[derive(Debug)]
pub struct Source {
    /// What the lane reads: the JPEG up to its end marker, or the whole file for the host route
    /// (the API's host decoders read the whole file too).
    pub image: Bytes,
    /// Which decoder makes the frame.
    pub origin: Origin,
    /// `(width, height)` of the upright frame; a decode of another size is refused.
    pub size: (u32, u32),
    /// `(width, height)` of the photo upright, what the answer reports: the frame's size, but for a
    /// photo larger than the cap, which is held reduced.
    pub photo_size: (u32, u32),
    /// The EXIF orientation 1 to 8 the frame's pixels were made in, answered as `frame`: the
    /// header's on the GPU route, the one the host decode applies on the host route.
    pub frame: u32,
    /// Bytes against `OP_FRAME_ENGINE_BUDGET_MIB` that decide `over_budget` (Python's need).
    pub need: u64,
    /// Bytes reserved: the need, or the frame and its resample scratch when that is more.
    pub reserve: u64,
    /// Bytes the host decode needs, reserved from the host decode budget before it starts (0 on
    /// the GPU route, which decodes on the card).
    pub host_need: u64,
    /// The container of a photo decoded reduced (a host-route photo larger than the cap), for the
    /// reduced-decode counter; `None` for every other photo.
    pub reduced: Option<&'static str>,
    /// `gpu` or `cpu_<reason>` (`src/domain/decode_route.py`).
    pub decode_route: String,
    /// The embedded profile the colour step reads (`JpegHeader::icc`; on the host route an `RGB`
    /// or `RGBA` image's, from `host::admit`).
    pub icc: Option<Vec<u8>>,
    /// Colour components of the frame the profile describes (`JpegHeader::components`; 3 on the
    /// host route, whose profile is a colour image's only).
    pub components: u32,
}

/// The source of `image` routed as `decided`, or the status that refuses it before any decode
/// (`corrupt` and `huge` from the route; `huge` and `decoder` from the host probe). `sides` are
/// the plan's rendition sides; `widths` gives the output widths the model inputs of an upright
/// frame of that size write, for the resample scratch (the renditions' are added here).
///
/// A photo whose content is read by a decoder that is switched off (`decoders`, from
/// `OP_UPLOAD_ACCEPTED_EXTENSIONS`) is refused as `decoder` before anything else.
///
/// # Errors
///
/// The photo's status when it is refused.
pub fn decide(
    image: &Bytes,
    decided: Route,
    max_megapixels: f64,
    decoders: &[String],
    sides: &[u32],
    widths: impl Fn((u32, u32)) -> Vec<u32>,
) -> Result<Source, &'static str> {
    if !host::decoder_allowed(image, decoders) {
        return Err("decoder");
    }
    let written = |(w, h): (u32, u32)| {
        let mut out = widths((w, h));
        out.extend(budget::rendition_widths(w, h, sides));
        out
    };
    match decided.decoder {
        Decoder::Refused(status) => Err(status),
        Decoder::Gpu => {
            let h = decided.header;
            let size = oriented_size(&h);
            Ok(Source {
                image: image.slice(..h.end.min(image.len())),
                origin: Origin::Gpu {
                    orientation: h.orientation,
                },
                size,
                photo_size: size,
                frame: h.orientation,
                need: budget::need_bytes(&h, sides),
                reserve: budget::reserve_bytes(&h, sides, &written(size)),
                host_need: 0,
                reduced: None,
                decode_route: "gpu".into(),
                icc: h.icc,
                components: h.components,
            })
        }
        Decoder::Cpu(reason) => {
            let admitted = host::admit(image, max_megapixels)?;
            let need = budget::host_need_bytes(admitted.stored, sides);
            Ok(Source {
                image: image.clone(),
                origin: Origin::Host {
                    scale: admitted.scale,
                },
                size: admitted.size,
                photo_size: admitted.photo_size,
                frame: admitted.frame,
                need,
                reserve: budget::host_reserve_bytes(need, admitted.size, &written(admitted.size)),
                host_need: admitted.need,
                reduced: (!admitted.scale.is_one()).then_some(admitted.container),
                // a camera RAW is never a JPEG, so the JPEG route's `not_jpeg` is replaced by the container
                decode_route: if admitted.container == "raw" {
                    "cpu_raw".to_owned()
                } else {
                    format!("cpu_{reason}")
                },
                icc: admitted.icc,
                components: 3,
            })
        }
    }
}
