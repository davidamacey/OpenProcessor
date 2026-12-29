//! A video's two stages over a file, on two threads as the service runs them, with each frame's
//! boxes and still handed to a callback in display order.
#![allow(
    dead_code,
    reason = "each test binary uses its own part of this module"
)]

use std::sync::Arc;
use std::time::Duration;

use frame_engine::video::analyser::{AnalyserConfig, StageSetup, stages};
use frame_engine::video::card::{Card, GpuPixels, GpuTrack};
use frame_engine::video::proto::AnalyseRequest;
use frame_engine::video::sampling::{FrameObs, FrameSize, StillOutcome};
use frame_engine::video::stage::{Bounds, Halt, Next, StagePair};
use gpu_video::demux::PacketSource;
use gpu_video::session::Decoder;

use super::detections::Cuda;

/// The stages of one video of `container` size on `card`, for `request`, as one of `active`
/// videos on the card (the look-ahead's W follows it).
///
/// # Panics
///
/// When the card side or the ring cannot be made.
#[must_use]
pub fn pair(
    card: &Arc<Card<Cuda>>,
    config: &AnalyserConfig,
    request: &AnalyseRequest,
    container: FrameSize,
    active: u32,
) -> StagePair {
    stages(
        GpuPixels::open(card, request.rotation_deg, None).expect("card side"),
        GpuTrack::new(card, None),
        StageSetup {
            config: Arc::new(config.clone()),
            request: request.clone(),
            container,
            halt: Halt::new(Box::new(|| None)),
            bounds: Bounds::for_idle(Duration::from_secs(30)),
            active_videos: Arc::new(move || active),
        },
    )
    .expect("the stages")
}

/// Feeds at most `max_packets` packets of `source` to `decoder`, whose display callbacks ticket the
/// frames, then the flush and the end; `each` takes every frame's boxes, still outcome and JPEG on
/// the track thread. The frames tracked.
///
/// # Errors
///
/// The text of a failed packet, decode, flush or stage.
pub fn drive(
    pair: StagePair,
    source: &mut dyn PacketSource,
    decoder: &mut dyn Decoder,
    max_packets: usize,
    mut each: impl FnMut(FrameObs, StillOutcome, Vec<u8>) + Send,
) -> Result<u64, String> {
    let StagePair { decode, track } = pair;
    std::thread::scope(|s| {
        let tracking = s.spawn(move || {
            let mut track = track;
            let mut frames = 0;
            loop {
                match track.next().map_err(|e| e.to_string())? {
                    Next::Frame { obs, still, jpeg } => {
                        each(obs, still, jpeg);
                        frames += 1;
                    }
                    Next::End(_) => return Ok::<u64, String>(frames),
                }
            }
        });
        let mut decode = decode;
        let fed = (|| {
            let mut packets = 0;
            while let Some(packet) = source.next_packet().map_err(|e| e.to_string())? {
                decoder
                    .decode(&packet, &mut *decode)
                    .map_err(|e| e.to_string())?;
                packets += 1;
                if packets >= max_packets {
                    break;
                }
            }
            decoder.flush(&mut *decode).map_err(|e| e.to_string())?;
            decode.end().map_err(|e| e.to_string())
        })();
        drop(decode);
        let tracked = tracking
            .join()
            .map_err(|_| "the track thread panicked".to_owned())?;
        fed?;
        tracked
    })
}
