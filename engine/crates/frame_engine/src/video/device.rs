//! The device legs of the service's seams: files as MP4 or Matroska demuxers, streams as NVDEC
//! decoders. (The third seam, the analyser, is `analyser.rs` over `card.rs`.)

use std::path::Path;

use gpu_video::VideoError;
use gpu_video::demux::{self, PacketSource, StreamInfo};
use gpu_video::session::{Decoder, NvdecFactory};

use super::service::{Decoders, Sources};

/// Opens files with the demuxer their first bytes name ([`demux::open`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct FileSources;

impl Sources for FileSources {
    fn open(&self, path: &Path) -> Result<Box<dyn PacketSource>, VideoError> {
        demux::open(path)
    }

    fn open_clip(&self, path: &Path) -> Result<Box<dyn PacketSource>, VideoError> {
        demux::open_clip(path)
    }
}

/// Makes NVDEC decoders on the engine's card.
#[derive(Clone)]
pub struct NvdecDecoders(pub NvdecFactory);

impl Decoders for NvdecDecoders {
    fn create(&self, info: &StreamInfo) -> Result<Box<dyn Decoder>, VideoError> {
        Ok(Box::new(self.0.decoder(info.codec)?))
    }
}

#[cfg(test)]
mod tests {
    use gpu_video::Refusal;

    use super::*;

    #[test]
    fn a_file_that_is_not_there_is_unreadable() {
        let err = FileSources
            .open(Path::new("/nonexistent/clip.mp4"))
            .map(|_| ())
            .expect_err("no such file");
        assert_eq!(err.refusal(), Some(Refusal::Unreadable));
    }

    #[test]
    fn a_file_that_is_not_a_video_is_unreadable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("notes.mp4");
        std::fs::write(&path, b"plain text, not a movie").expect("write");
        let err = FileSources
            .open(&path)
            .map(|_| ())
            .expect_err("not a video");
        assert_eq!(err.refusal(), Some(Refusal::Unreadable));
    }
}
