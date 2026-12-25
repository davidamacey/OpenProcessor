//! The input writer's descriptor block on a card: launches queued one behind the other, with no
//! wait between them, each read their own descriptors. That one launch writes the right bytes is
//! `video_letterbox_device.rs`'s to show. `scripts/test/gpu_device_tests.sh` runs it.
#![cfg(feature = "gpu-tests")]

use std::sync::Arc;

use frame_engine::branches::{InputSpec, faces};
use frame_engine::kernels::{FrameRef, PrepKernels, Resample};
use frame_engine::video::analyser::DeviceCall;
use frame_engine::video::kernel::{InputWrite, InputWriter, VideoKernels};
use gpu_frame::{Context, DeviceBuf, DeviceCap, DeviceRange, FramePool, Kernels, Stream};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
/// More canvases than one launch takes, so a frame's call is two launches.
const PASSES: usize = 12;

struct Shown(DeviceBuf);

impl DeviceRange for Shown {
    fn device_addr(&self) -> u64 {
        self.0.device_addr()
    }

    fn byte_len(&self) -> usize {
        self.0.byte_len()
    }
}

impl FrameRef for Shown {
    fn width(&self) -> u32 {
        WIDTH
    }

    fn height(&self) -> u32 {
        HEIGHT
    }
}

/// The input of one frame: its picture, its canvases (each smaller than the last, and than the
/// same one of the frame before) and its fill.
struct Case {
    frame: Shown,
    input: InputSpec,
    passes: Vec<Resample>,
    fill: u8,
}

struct Rig {
    stream: Arc<Stream>,
    pool: FramePool,
    prep: PrepKernels,
    video: VideoKernels,
    writer: InputWriter,
}

impl Rig {
    fn new() -> Self {
        let ctx = Context::new(0).expect("a card");
        let stream = Stream::new(&ctx).expect("stream");
        let loader = Kernels::new(&ctx).expect("kernel loader");
        Self {
            pool: FramePool::new(&ctx, DeviceCap::new(512 << 20)).expect("pool"),
            prep: PrepKernels::load(&loader).expect("prep kernels"),
            video: VideoKernels::load(ctx.ordinal()).expect("video kernels"),
            writer: InputWriter::new(Arc::clone(&stream)).expect("an input writer"),
            stream,
        }
    }

    fn case(&self, n: u8) -> Case {
        let rgb: Vec<u8> = (0..WIDTH as usize * HEIGHT as usize * 3)
            .map(|i| (i * (2 * usize::from(n) + 3) % 251) as u8)
            .collect();
        let frame = self.pool.alloc(rgb.len(), &self.stream).expect("alloc");
        self.stream.copy_from_host(&frame, 0, &rgb).expect("upload");
        let call = faces::rect_call(WIDTH, HEIGHT, 640, 384).expect("a call");
        let one = call.resamples[0];
        let passes = (0..PASSES)
            .map(|i| {
                let less = 4 * (i as i64 + i64::from(n));
                let size = [one.size[0] - less, one.size[1] - less];
                Resample {
                    dst_offset: i * 3 * 640 * 384,
                    size,
                    window: [0, 0, size[0], size[1]],
                    ..one
                }
            })
            .collect();
        Case {
            frame: Shown(frame),
            input: InputSpec {
                name: call.input.name,
                shape: [PASSES as i64, 3, 384, 640],
            },
            passes,
            fill: n,
        }
    }

    /// Queues the input of `case` on a buffer poisoned first; nothing waits.
    fn queue(&mut self, case: &Case) -> DeviceBuf {
        let bytes = case.input.bytes();
        let out = self.pool.alloc(bytes, &self.stream).expect("alloc");
        self.stream.memset(&out, 0, bytes, 0xEE).expect("poison");
        let call = DeviceCall {
            model: "m",
            input: &case.input,
            fill: case.fill,
            resamples: &case.passes,
            outputs: &[],
        };
        let write = InputWrite {
            call: &call,
            input: &out,
        };
        self.video
            .write_inputs(
                &self.prep,
                &mut self.writer,
                &self.pool,
                &case.frame,
                &[write],
            )
            .expect("queued");
        out
    }

    fn read(&self, out: &DeviceBuf) -> Vec<u8> {
        self.stream.read_to_host(out).expect("read back")
    }
}

/// With a frame's launches still queued the next one's descriptors must not reach them: the inputs
/// of a run of frames queued together equal the ones written with the card idle between them.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn queued_launches_that_share_the_descriptor_block_each_write_their_own_input() {
    let mut rig = Rig::new();
    let cases: Vec<Case> = (0..6).map(|n| rig.case(n)).collect();
    let alone: Vec<Vec<u8>> = cases
        .iter()
        .map(|case| {
            let out = rig.queue(case);
            rig.read(&out)
        })
        .collect();
    let queued: Vec<DeviceBuf> = cases.iter().map(|case| rig.queue(case)).collect();
    for (n, (out, want)) in queued.iter().zip(&alone).enumerate() {
        assert!(n == 0 || *want != alone[n - 1], "frames {n} differ");
        assert!(rig.read(out) == *want, "frame {n}: another frame's input");
    }
}
