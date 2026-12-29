use std::collections::VecDeque;

use gpu_video::VideoError;
use gpu_video::demux::{Packet, PacketSource, StreamInfo, VideoCodec};

use super::*;

/// A file of packets at these times, in the order of the file.
struct Times(StreamInfo, VecDeque<i64>);

impl PacketSource for Times {
    fn info(&self) -> &StreamInfo {
        &self.0
    }

    fn seek(&mut self, t_s: f64) -> f64 {
        t_s
    }

    fn next_packet(&mut self) -> Result<Option<Packet>, VideoError> {
        Ok(self.1.pop_front().map(|pts_us| Packet {
            data: Vec::new(),
            pts_us,
            key: false,
            discontinuity: false,
        }))
    }
}

fn frames() -> ClipFrames {
    ClipFrames {
        picked: vec![40, 80],
        first_us: 40,
        last_us: 100,
        feed_until_us: 80,
    }
}

#[test]
fn a_run_holds_its_range_and_answers_what_was_picked() {
    let frames = frames();
    let of = |holds: &dyn Fn(i64) -> bool| -> Vec<i64> {
        (0..=140).step_by(20).filter(|&at| holds(at)).collect()
    };
    assert_eq!(of(&|at| frames.holds(at)), [40, 60, 80, 100]);
    assert_eq!(of(&|at| frames.picks(at)), [40, 80]);
}

#[test]
fn the_file_is_read_up_to_the_last_packet_a_run_needs() {
    // frame 60 is stored after 80, which it is shown before
    let info = StreamInfo {
        codec: VideoCodec::H264,
        width: 64,
        height: 64,
        duration_s: 1.0,
        samples: 6,
        start_s: 0.0,
    };
    let stored = Times(info, VecDeque::from([0, 40, 100, 80, 60, 140]));
    let mut source = ClipSource::new(Box::new(stored), Arc::new(frames()));
    let mut read = Vec::new();
    while let Some(packet) = source.next_packet().expect("a packet") {
        read.push(packet.pts_us);
    }
    assert_eq!(read, [0, 40, 100, 80]);
}
