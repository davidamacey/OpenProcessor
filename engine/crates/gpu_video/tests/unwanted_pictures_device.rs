//! [`FrameSink::wants`] on a card: a picture the sink refuses is never mapped, and the pictures it
//! takes are the ones a sink that takes all of them sees. The clips are the crate's own fixtures.
//! `scripts/test/gpu_device_tests.sh` runs it.
#![cfg(feature = "gpu-tests")]

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;

use cudakit::cudarc::driver::{result, sys};
use gpu_video::VideoError;
use gpu_video::session::{DecodedFrame, Decoder, FrameSink, NvdecFactory, Picture, ReadsDone};

/// Takes one picture in `every` and hashes both planes of those on the host, noting the time of
/// every picture it was asked of.
struct Sampled {
    every: usize,
    asked: Vec<i64>,
    read: Vec<(i64, u64)>,
}

impl FrameSink for Sampled {
    fn wants(&mut self, picture: &Picture) -> Result<bool, VideoError> {
        self.asked.push(picture.pts_us);
        Ok((self.asked.len() - 1).is_multiple_of(self.every))
    }

    fn frame(&mut self, f: &DecodedFrame) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
        let rows = f.coded_height as usize;
        let mut planes = vec![0_u8; f.chroma_offset() + f.pitch * rows.div_ceil(2)];
        // SAFETY: the event is the session's own and the mapped planes hold those bytes, both until
        // this call returns; the copy starts once the event is over.
        unsafe {
            result::event::synchronize(f.ready_event as sys::CUevent).expect("the frame is ready");
            result::memcpy_dtoh_sync(&mut planes, f.luma_ptr).expect("copy the planes");
        }
        let mut hash = DefaultHasher::new();
        planes.hash(&mut hash);
        self.read.push((f.pts_us, hash.finish()));
        Ok(None)
    }
}

fn sampled(factory: &NvdecFactory, name: &str, every: usize) -> Sampled {
    let clip = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let mut source = gpu_video::demux::open(&clip).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut decoder = factory.decoder(source.info().codec).expect("decoder");
    let mut sink = Sampled {
        every,
        asked: Vec::new(),
        read: Vec::new(),
    };
    while let Some(packet) = source.next_packet().expect("packet") {
        decoder.decode(&packet, &mut sink).expect("decode");
    }
    decoder.flush(&mut sink).expect("flush");
    sink
}

/// The sink hears of every picture in display order, and the ones it takes hold the pixels they
/// hold when every picture is mapped: 8-bit, 10-bit, B frames and a sequence change.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_picture_the_sink_does_not_want_is_not_mapped_and_the_others_keep_their_pixels() {
    let factory = NvdecFactory::open(0).expect("NVDEC on card 0");
    for name in [
        "bf2_30fps.mp4",
        "seq_a.mp4",
        "seq_b.mp4",
        "card_hevc.mkv",
        "card_hevc10.mp4",
    ] {
        let (all, half) = (sampled(&factory, name, 1), sampled(&factory, name, 2));
        assert!(all.read.len() > 2, "{name}: {} pictures", all.read.len());
        let shown: Vec<i64> = all.read.iter().map(|&(pts, _)| pts).collect();
        assert_eq!(half.asked, shown, "{name}: asked of every picture");
        let wanted: Vec<(i64, u64)> = all.read.iter().copied().step_by(2).collect();
        assert_eq!(half.read, wanted, "{name}: the wanted pictures");
    }
}

/// An interlaced clip maps every picture without asking: the deinterlacer reads the neighbours of
/// the picture it writes.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn an_interlaced_clip_maps_every_picture_unasked() {
    let factory = NvdecFactory::open(0).expect("NVDEC on card 0");
    let name = "interlaced_h264.mp4";
    let (all, half) = (sampled(&factory, name, 1), sampled(&factory, name, 2));
    assert!(half.asked.is_empty(), "asked of {:?}", half.asked);
    assert!(!all.read.is_empty(), "no picture");
    assert_eq!(half.read, all.read);
}
