//! Whether the card has nvJPEG's hardware JPEG decode engine, and why not when it has none.
//!
//! The engine (`NVJPEG_BACKEND_HARDWARE`) is on the A100 and A30 (Ampere data-centre), Hopper,
//! Ada, Blackwell and Jetson Thor parts; the RTX A6000 and RTX 3080 Ti the owner's host has do
//! not carry it (nvJPEG documentation, "nvJPEG Hardware Decode" and the backend list of
//! `nvjpegCreateEx`, CUDA 13.x). The library does not name the status a card without the engine
//! answers, so [`HardwareProbe::from_answer`] takes whatever the create or info call answered and
//! keeps it as the recorded reason; the lane then decodes on the GPU-hybrid and hybrid backends
//! as before. The engine decodes through the batched API only (`nvjpegDecodeBatched`), baseline
//! single-scan streams of one or three components, no 4:1:0 or 4:1:1 subsampling.

use std::fmt;

use crate::nvjpeg::status::NvjpegFailure;

/// The most images one hardware batch holds. The engine pipelines a batch; the bound keeps one
/// call's frames, held inputs and arrays small.
pub const MAX_HARDWARE_BATCH: usize = 64;

/// Why the hardware backend is not in use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HardwareUnavailable {
    /// The library created the handle and counts no decode engine on this card.
    NoEngine,
    /// A create or info call of the hardware backend failed with this status.
    Refused(NvjpegFailure),
}

impl fmt::Display for HardwareUnavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoEngine => write!(f, "the card has no hardware JPEG decode engine"),
            Self::Refused(e) => write!(f, "the hardware backend was refused: {e}"),
        }
    }
}

/// The outcome of asking the library for the hardware backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HardwareProbe {
    /// The library counts at least one engine with at least one core.
    Available {
        /// Decode engines on the card (`nvjpegGetHardwareDecoderInfo`).
        engines: u32,
        /// Cores in each engine.
        cores_per_engine: u32,
    },
    /// The backend is not used; the lanes decode on the other two backends.
    Unavailable(HardwareUnavailable),
}

impl HardwareProbe {
    /// Classify what the create and info calls answered: the engine and core counts, or the
    /// failing call.
    pub fn from_answer(answer: Result<(u32, u32), NvjpegFailure>) -> Self {
        match answer {
            Err(e) => Self::Unavailable(HardwareUnavailable::Refused(e)),
            Ok((engines, cores_per_engine)) if engines == 0 || cores_per_engine == 0 => {
                Self::Unavailable(HardwareUnavailable::NoEngine)
            }
            Ok((engines, cores_per_engine)) => Self::Available {
                engines,
                cores_per_engine,
            },
        }
    }

    /// Whether lanes may take the hardware path.
    pub fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }

    /// The recorded reason the backend is not used, `None` when it is.
    pub fn reason(&self) -> Option<&HardwareUnavailable> {
        match self {
            Self::Available { .. } => None,
            Self::Unavailable(r) => Some(r),
        }
    }
}

impl fmt::Display for HardwareProbe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Available {
                engines,
                cores_per_engine,
            } => write!(
                f,
                "hardware JPEG decode: {engines} engine(s) of {cores_per_engine} core(s)"
            ),
            Self::Unavailable(r) => write!(f, "hardware JPEG decode not used: {r}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvjpeg::status::NvjpegStatus;

    fn failure(call: &'static str, status: i32) -> NvjpegFailure {
        NvjpegFailure {
            call,
            status: NvjpegStatus(status),
        }
    }

    #[test]
    fn a_card_that_refuses_the_backend_falls_back_and_the_status_is_the_recorded_reason() {
        for status in [7, 9] {
            let probe = HardwareProbe::from_answer(Err(failure("nvjpegCreateExV2", status)));
            assert!(!probe.is_available());
            let reason = probe.reason().expect("a reason");
            assert_eq!(
                *reason,
                HardwareUnavailable::Refused(failure("nvjpegCreateExV2", status))
            );
            let text = probe.to_string();
            assert!(
                text.contains("nvjpegCreateExV2") && text.contains(NvjpegStatus(status).name()),
                "{text}"
            );
        }
    }

    #[test]
    fn a_handle_that_counts_no_engine_is_unavailable_with_its_own_reason() {
        for counts in [(0, 0), (0, 5), (2, 0)] {
            let probe = HardwareProbe::from_answer(Ok(counts));
            assert_eq!(
                probe.reason(),
                Some(&HardwareUnavailable::NoEngine),
                "{counts:?}"
            );
            assert!(probe.to_string().contains("no hardware JPEG decode engine"));
        }
    }

    #[test]
    fn a_card_with_engines_is_available_and_has_no_reason() {
        let probe = HardwareProbe::from_answer(Ok((1, 5)));
        assert_eq!(
            probe,
            HardwareProbe::Available {
                engines: 1,
                cores_per_engine: 5
            }
        );
        assert!(probe.is_available() && probe.reason().is_none());
    }
}
