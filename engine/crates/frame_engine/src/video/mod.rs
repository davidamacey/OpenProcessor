//! The video analysis service of the engine: `op.video_engine.v1`, the contract the C++ video engine
//! served and the Python analysis worker calls (plan section 6.7, `engine/video_engine/proto/`).
//!
//! ```text
//! file -> Mp4Demuxer -> NVDEC (gpu_video) -> a frame at a time into an Analyser
//!      -> boxes and tracks -> WindowBuilder -> stills and window ends -> the gRPC stream
//! ```
//!
//! - [`slots`]: K slots, some held for fresh videos, solo requests, a bounded waiting line;
//! - [`sampling`]: which frames get a still, the geometry of a shown frame (codec crop, container
//!   fit, rotation), the track book and the window builder: the rules of the C++ engine's `core/`,
//!   ported with their tests;
//! - [`clip`]: the run of a clip of the task layer, whose frames are picked before it starts;
//! - [`stills`]: the still encoder seam and its size rule;
//! - [`device`]: the files and decoders of the real service (the MP4 and Matroska demuxers, NVDEC);
//! - [`service`]: the tonic service, the request checks, the refusal mapping and the per-video run;
//! - [`analyser`] and [`analysers`]: the analysis of one video as two stages, the decode side (shown
//!   frame, detector calls, still) over [`analyser::FrontCard`] and the track side (answers,
//!   tracker, observations) over [`analyser::TrackCard`], and the factory the service takes, which
//!   builds each video's configuration from the tasks its request states (the object detector it
//!   names, faces or not: a video calls only those models, and one with neither converts a frame
//!   only for a due still);
//! - [`metrics`]: the stage timers of a run's two threads and the run's totals;
//! - [`ring`]: the ring of a video's shown frames, each slot reused only after its readers' fences;
//! - [`stage`]: the model calls of a frame as the video submits them, together, each owning its
//!   input slot;
//! - [`convert`] and [`kernel`]: the decoded frame (NV12 or P016) to the shown RGB frame, the `vprep` kernels
//!   and its host reference;
//! - [`card`]: the real card side, over the photo engine's resources, and [`canvases`]: the
//!   model inputs of a frame as canvases for one letterbox launch;
//! - [`settings`], [`models`] and [`wiring`]: the settings, what the detectors' manifests tell, and
//!   the start inside the engine process.
//!
//! Decoding, analysis (orient, detect, track, encode) and demuxing are traits here, so the rules
//! above are tested with stubs and no card; the device legs are `gpu_video::session::NvdecDecoder`
//! and [`card::GpuPixels`] over the resident detectors.

pub mod analyser;
pub mod analysers;
pub mod canvases;
pub mod card;
pub mod clip;
pub mod convert;
pub mod device;
pub mod encoders;
pub mod kernel;
pub mod metrics;
pub mod models;
pub mod proto;
pub mod ring;
pub mod sampling;
pub mod service;
pub mod settings;
pub mod slots;
pub mod stage;
pub mod stills;
#[cfg(test)]
pub mod test_support;
pub mod vectors;
pub mod wiring;
