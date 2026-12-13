//! What the gate's device tests share: the card with the visual tracker's kernels and the analyser's
//! settings read from the repository (the arm of plan 06a F1 comes from the environment), and the
//! decode of one clip frame by frame.
#![allow(
    dead_code,
    reason = "each test binary uses its own part of this module"
)]

use std::path::Path;
use std::sync::Arc;

use frame_engine::video::analyser::AnalyserConfig;
use frame_engine::video::card::Card;
use frame_engine::video::device::{FileSources, NvdecDecoders};
use frame_engine::video::sampling::{FrameSize, frame_geometry};
use frame_engine::video::service::{Decoders, Sources};
use frame_engine::video::wiring::analyser_config;
use gpu_nn::kernels::{Options, open_runtime};
use gpu_track::dcf::device::DcfKernels;
use gpu_video::VideoError;
use gpu_video::session::{DecodedFrame, FrameSink, NvdecFactory, ReadsDone};

use super::detections::Cuda;
use super::{apply_arm, clips, load_models, models_dir, rig, settings_with, shipped_profiles};

/// The card with the visual tracker's kernels, and the analyser's settings from the repository.
pub struct Setup {
    pub card: Arc<Card<Cuda>>,
    pub config: AnalyserConfig,
    // keeps the tokio runtime that the card's calls block on
    pub rt: tokio::runtime::Runtime,
    pub _native: frame_engine::engine::native::Native<gpu_runtime::CudaDevice>,
}

pub fn setup(slots_setting: Option<u32>) -> Setup {
    let models = models_dir();
    let rig = rig(&models);
    let first = clips().remove(0).0;
    let video = settings_with(
        first.ancestors().nth(2).expect("a folder two levels up"),
        slots_setting,
    );
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("runtime");
    load_models(&rt, &rig, &video);
    let mut config = analyser_config(&video, &models, &shipped_profiles()).expect("detector facts");
    apply_arm(&mut config);
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("kernel runtime"));
    let visual = Arc::new(DcfKernels::load(runtime).expect("the track kernels"));
    let card = Arc::new(Card::new(rig.parts, rt.handle().clone(), Some(visual)).expect("card"));
    Setup {
        card,
        config,
        rt,
        _native: rig.native,
    }
}

/// Decodes `path` and hands each frame, with its shown geometry, to `each`.
pub fn decode_clip(
    path: &Path,
    rotation: i32,
    mut each: impl FnMut(
        &DecodedFrame,
        &frame_engine::video::sampling::Geometry,
    ) -> Result<(), VideoError>,
) -> (u64, FrameSize) {
    struct Sink<'a, F> {
        container: FrameSize,
        rotation: i32,
        frames: u64,
        each: &'a mut F,
    }
    impl<F> FrameSink for Sink<'_, F>
    where
        F: FnMut(&DecodedFrame, &frame_engine::video::sampling::Geometry) -> Result<(), VideoError>,
    {
        fn frame(
            &mut self,
            frame: &DecodedFrame,
        ) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
            if frame.pts_us < 0 {
                return Ok(None);
            }
            let d = frame.display;
            let geometry = frame_geometry(
                (d.left, d.top, d.right, d.bottom),
                self.container,
                self.rotation,
            );
            self.frames += 1;
            (self.each)(frame, &geometry)?;
            Ok(None)
        }
    }
    let mut source = FileSources.open(path).expect("demux");
    let info = source.info().clone();
    let factory = NvdecFactory::open(0).expect("NVDEC");
    let mut decoder = NvdecDecoders(factory).create(&info).expect("decoder");
    let container = FrameSize {
        width: info.width,
        height: info.height,
    };
    let mut sink = Sink {
        container,
        rotation,
        frames: 0,
        each: &mut each,
    };
    while let Some(packet) = source.next_packet().expect("packet") {
        decoder.decode(&packet, &mut sink).expect("decode");
    }
    decoder.flush(&mut sink).expect("flush");
    (sink.frames, container)
}
