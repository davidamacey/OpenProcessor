//! Video decode for the native engine (v0.8.0 plan section 6.7): a file's packets, and the frames
//! NVDEC makes of them in device memory.
//!
//! - [`demux`]: MP4 and MOV files read with `mp4-atom`, key-frame seeks, the samples turned into the
//!   bitstream forms the decoder's parser takes ([`annexb`]);
//! - [`ffi`]: `libnvcuvid` (the driver's, from the NVIDIA Video Codec SDK API) opened at run time;
//! - [`session`]: the parser and decoder of one video, handing each frame to a [`session::FrameSink`]
//!   as mapped device NV12.
//!
//! The crate names no workspace crate. The driver context comes in as a `cudakit` context, and the
//! decoder and the packet source are traits so the engine's tests run them with stubs and no card.

pub mod annexb;
pub mod demux;
mod error;
pub mod ffi;
pub mod session;

pub use error::{Refusal, VideoError};
