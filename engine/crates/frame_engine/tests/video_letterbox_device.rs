//! The letterbox kernel as the video's input writer, against the two-pass path it replaces: every
//! byte of a detector input written by one `vprep_letterbox_u8` launch must equal the bytes the
//! fill and the photo path's two resample passes leave (a fill of the whole input, then
//! `resample_h` and `resample_v` of each resample), exactly. The frames are converted from random
//! NV12 and P016 planes through the video convert, so the inputs are what a decoded video makes.
//! Needs a card:
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 cargo test -p frame_engine --features gpu-tests --test video_letterbox_device`.
#![cfg(feature = "gpu-tests")]

use std::sync::Arc;

use gpu_frame::{Context, DeviceBuf, DeviceCap, DeviceRange, FramePool, Kernels, Stream};
use gpu_video::session::{ColourSpec, DecodedFrame, Matrix, PixelFormat, Rect};

use frame_engine::branches::{InputSpec, detect, faces};
use frame_engine::kernels::{
    Filter, FrameRef, PrepKernels, Resample, WEIGHT_CACHE_BYTES, WeightCache,
};
use frame_engine::video::analyser::DeviceCall;
use frame_engine::video::convert::Planes;
use frame_engine::video::kernel::{InputWrite, InputWriter, VideoKernels};
use frame_engine::video::sampling::{FrameSize, Geometry, displayed_size};

/// Bytes from a fixed-seed xorshift, so a failure repeats.
fn noise(len: usize, mut x: u64) -> Vec<u8> {
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// The shown frame, as the kernels read it.
struct Shown {
    buf: DeviceBuf,
    width: u32,
    height: u32,
}

impl DeviceRange for Shown {
    fn device_addr(&self) -> u64 {
        self.buf.device_addr()
    }

    fn byte_len(&self) -> usize {
        self.buf.byte_len()
    }
}

impl FrameRef for Shown {
    fn width(&self) -> u32 {
        self.width
    }

    fn height(&self) -> u32 {
        self.height
    }
}

struct Rig {
    stream: Arc<Stream>,
    pool: FramePool,
    prep: PrepKernels,
    video: VideoKernels,
    /// The weight sets of the two-pass path; the letterbox has its writer's own.
    weights: WeightCache<DeviceBuf>,
    writer: InputWriter,
}

impl Rig {
    fn new() -> Self {
        let ctx = Context::new(0).expect("a card");
        let stream = Stream::new(&ctx).expect("stream");
        let pool = FramePool::new(&ctx, DeviceCap::new(512 << 20)).expect("pool");
        let loader = Kernels::new(&ctx).expect("kernel loader");
        Self {
            writer: InputWriter::new(Arc::clone(&stream)).expect("an input writer"),
            stream,
            pool,
            prep: PrepKernels::load(&loader).expect("prep kernels"),
            video: VideoKernels::load(ctx.ordinal()).expect("video kernels"),
            weights: WeightCache::new(WEIGHT_CACHE_BYTES),
        }
    }

    /// A decoded frame of random planes turned into the shown RGB frame on the card.
    fn shown(&self, format: PixelFormat, coded: (u32, u32), rotation: i32, seed: u64) -> Shown {
        let bytes_per = if format == PixelFormat::Nv12 { 1 } else { 2 };
        let planes = Planes {
            format,
            pitch: coded.0 as usize * bytes_per + 28,
            coded_width: coded.0,
            coded_height: coded.1,
        };
        let host = noise(planes.bytes(), seed);
        let src = self.pool.alloc(host.len(), &self.stream).expect("alloc");
        self.stream.copy_from_host(&src, 0, &host).expect("upload");
        let geometry = Geometry {
            left: 0,
            top: 0,
            width: coded.0,
            height: coded.1,
            shown: displayed_size(
                FrameSize {
                    width: coded.0,
                    height: coded.1,
                },
                rotation,
            ),
        };
        let frame = DecodedFrame {
            pts_us: 0,
            format,
            coded_width: coded.0,
            coded_height: coded.1,
            display: Rect {
                left: 0,
                top: 0,
                right: coded.0,
                bottom: coded.1,
            },
            colour: ColourSpec {
                matrix: Matrix::Bt709,
                full_range: false,
            },
            luma_ptr: src.device_addr(),
            pitch: planes.pitch,
            ready_event: 0,
            decode_surfaces: 0,
        };
        let size = geometry.shown;
        let buf = self
            .pool
            .alloc(size.width as usize * size.height as usize * 3, &self.stream)
            .expect("alloc");
        self.video
            .convert(&self.stream, &frame, &geometry, rotation, &buf)
            .expect("convert");
        self.stream.synchronize().expect("sync");
        Shown {
            buf,
            width: size.width,
            height: size.height,
        }
    }

    /// The input the old way: the whole input filled, then every resample's two passes.
    fn two_pass(&mut self, frame: &Shown, input: &InputSpec, fill: u8, rs: &[Resample]) -> Vec<u8> {
        let out = self.pool.alloc(input.bytes(), &self.stream).expect("alloc");
        self.stream.memset(&out, 0, out.len(), fill).expect("fill");
        for r in rs {
            let sets = self
                .prep
                .weights(&mut self.weights, &self.pool, &self.stream, r)
                .expect("weights");
            self.prep
                .resample(&self.pool, &self.stream, frame, &out, r, &sets)
                .expect("resample");
        }
        self.stream.read_to_host(&out).expect("read back")
    }

    /// The input as the video writes it: one letterbox launch, on a buffer poisoned first so a byte
    /// the kernel does not write shows.
    fn letterbox(
        &mut self,
        frame: &Shown,
        input: &InputSpec,
        fill: u8,
        rs: &[Resample],
    ) -> Vec<u8> {
        let out = self.pool.alloc(input.bytes(), &self.stream).expect("alloc");
        self.stream
            .memset(&out, 0, out.len(), 0xEE)
            .expect("poison");
        let call = DeviceCall {
            model: "m",
            input,
            fill,
            resamples: rs,
            outputs: &[],
        };
        self.video
            .write_inputs(
                &self.prep,
                &mut self.writer,
                &self.pool,
                frame,
                &[InputWrite {
                    call: &call,
                    input: &out,
                }],
            )
            .expect("letterbox");
        self.stream.read_to_host(&out).expect("read back")
    }

    fn check(&mut self, label: &str, frame: &Shown, input: &InputSpec, fill: u8, rs: &[Resample]) {
        let want = self.two_pass(frame, input, fill, rs);
        let got = self.letterbox(frame, input, fill, rs);
        assert_eq!(got.len(), want.len(), "{label}");
        let off = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!("{label}: {off} of {} bytes differ", got.len());
        assert_eq!(off, 0, "{label}");
    }
}

const SIZES: [(u32, u32); 4] = [(101, 57), (640, 360), (1280, 720), (1921, 1081)];

/// The object detector's canvas, square and rect, with both filters the photo path and the video
/// use for it.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn object_canvases_equal_the_two_pass_bytes_on_nv12_and_p016_square_and_rect_in_every_turn() {
    let mut rig = Rig::new();
    for format in [PixelFormat::Nv12, PixelFormat::P016] {
        for coded in SIZES {
            for rotation in [0, 90, 180, 270] {
                let frame = rig.shown(format, coded, rotation, 0x9E37_79B9_7F4A_7C15);
                for (net_w, net_h) in [(640, 640), (640, 384), (384, 640)] {
                    for filter in [Filter::Bilinear, Filter::Antialias] {
                        let mut c =
                            detect::canvas_rect(net_w, net_h, 114, frame.width, frame.height)
                                .expect("a canvas");
                        c.resample.filter = filter;
                        rig.check(
                            &format!("{format:?} {coded:?} turn {rotation} net {net_w}x{net_h} {filter:?}"),
                            &frame,
                            &c.input,
                            c.fill,
                            std::slice::from_ref(&c.resample),
                        );
                    }
                }
            }
        }
    }
}

/// The face detector's whole-frame pass at the top-left of a zero-filled input, square and rect.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn face_inputs_equal_the_two_pass_bytes() {
    let mut rig = Rig::new();
    for coded in SIZES {
        for rotation in [0, 90] {
            let frame = rig.shown(PixelFormat::Nv12, coded, rotation, 0x1234_5678_9ABC_DEF1);
            for (net_w, net_h) in [(640, 640), (640, 384), (384, 640)] {
                let call =
                    faces::rect_call(frame.width, frame.height, net_w, net_h).expect("a call");
                rig.check(
                    &format!("faces {coded:?} turn {rotation} net {net_w}x{net_h}"),
                    &frame,
                    &call.input,
                    0,
                    &call.resamples,
                );
            }
        }
    }
}

/// A batch of passes: each pass its own canvas of one input, written by one launch.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_batch_of_face_passes_equals_the_two_pass_bytes() {
    let mut rig = Rig::new();
    let frame = rig.shown(PixelFormat::Nv12, (1280, 720), 0, 0x00DD_BA11);
    let call = faces::rect_call(frame.width, frame.height, 640, 384).expect("a call");
    let canvas = 3 * 640 * 384;
    let one = call.resamples[0];
    let mut passes = vec![one; 3];
    for (i, r) in passes.iter_mut().enumerate() {
        r.dst_offset = i * canvas;
        // a different scale per pass so the three canvases differ
        r.size = [one.size[0] - 8 * i as i64, one.size[1] - 8 * i as i64];
        r.window = [0, 0, r.size[0], r.size[1]];
    }
    let input = InputSpec {
        name: call.input.name,
        shape: [3, 3, 384, 640],
    };
    rig.check("three passes", &frame, &input, 0, &passes);
}

/// The two detectors' inputs of one frame written by a single launch, as the video submits them.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn both_detectors_inputs_of_a_frame_in_one_launch_equal_the_two_pass_bytes() {
    let mut rig = Rig::new();
    let frame = rig.shown(PixelFormat::P016, (1920, 1080), 0, 0xC0FF_EE00_1234_5678);
    let mut object = detect::canvas_rect(640, 384, 114, frame.width, frame.height).expect("canvas");
    object.resample.filter = Filter::Bilinear;
    let face = faces::rect_call(frame.width, frame.height, 640, 384).expect("a call");
    let want_object = rig.two_pass(
        &frame,
        &object.input,
        object.fill,
        std::slice::from_ref(&object.resample),
    );
    let want_face = rig.two_pass(&frame, &face.input, 0, &face.resamples);

    let objects_in = rig
        .pool
        .alloc(object.input.bytes(), &rig.stream)
        .expect("alloc");
    let faces_in = rig
        .pool
        .alloc(face.input.bytes(), &rig.stream)
        .expect("alloc");
    for buf in [&objects_in, &faces_in] {
        rig.stream.memset(buf, 0, buf.len(), 0xEE).expect("poison");
    }
    let calls = [
        DeviceCall {
            model: "objects",
            input: &object.input,
            fill: object.fill,
            resamples: std::slice::from_ref(&object.resample),
            outputs: &[],
        },
        DeviceCall {
            model: "faces",
            input: &face.input,
            fill: 0,
            resamples: &face.resamples,
            outputs: &[],
        },
    ];
    rig.video
        .write_inputs(
            &rig.prep,
            &mut rig.writer,
            &rig.pool,
            &frame,
            &[
                InputWrite {
                    call: &calls[0],
                    input: &objects_in,
                },
                InputWrite {
                    call: &calls[1],
                    input: &faces_in,
                },
            ],
        )
        .expect("one launch");
    for (label, buf, want) in [
        ("object input", &objects_in, &want_object),
        ("face input", &faces_in, &want_face),
    ] {
        let got = rig.stream.read_to_host(buf).expect("read");
        let off = got.iter().zip(want).filter(|(a, b)| a != b).count();
        assert!(
            got.len() == want.len() && off == 0,
            "{label}: {off} bytes differ"
        );
    }
}

/// An input that is not whole canvases is refused before anything is queued.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn an_input_the_kernel_cannot_write_whole_is_refused() {
    let mut rig = Rig::new();
    let frame = rig.shown(PixelFormat::Nv12, (640, 360), 0, 7);
    let c = detect::canvas(640, 114, frame.width, frame.height).expect("a canvas");
    let backwards = Resample {
        plane: -c.resample.plane,
        ..c.resample
    };
    let out = rig.pool.alloc(c.input.bytes(), &rig.stream).expect("alloc");
    let call = DeviceCall {
        model: "m",
        input: &c.input,
        fill: c.fill,
        resamples: std::slice::from_ref(&backwards),
        outputs: &[],
    };
    let refused = rig.video.write_inputs(
        &rig.prep,
        &mut rig.writer,
        &rig.pool,
        &frame,
        &[InputWrite {
            call: &call,
            input: &out,
        }],
    );
    assert!(refused.is_err());
}
