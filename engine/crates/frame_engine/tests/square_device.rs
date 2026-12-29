//! The square of a photo on a card (`branches::square`): one JPEG in each of the 8 EXIF orientations,
//! through the photo flow, against a reference made on the host. The reference turns the pixels the
//! card itself decodes from the file without a tag, so two JPEG decoders are not compared, and squeezes
//! them with the arithmetic of SAM 3's own preparation, written out here. Needs a card:
//! `CUDAKIT_REQUIRE_GPU=1 CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --features gpu-tests --test square_device -- --ignored`.
#![cfg(feature = "gpu-tests")]

#[expect(dead_code, reason = "no model runs here: only its card is used")]
mod yolo_card;

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use frame_engine::admission::{FrameHold, RequestClock};
use frame_engine::branches::ocr::ctc::CtcDecoder;
use frame_engine::branches::square::{self, SIDE};
use frame_engine::colour::ColourStep;
use frame_engine::engine::Gpu;
use frame_engine::kernels::{Filter, Resample, orient_host};
use frame_engine::photo::budget::{GpuBudget, HostDecodeBudget};
use frame_engine::photo::device::{DecodeJob, Decoded, Device, Write};
use frame_engine::photo::read::KeyedRoots;
use frame_engine::photo::source::Origin;
use frame_engine::photo::{PhotoFlow, PhotoSettings};
use frame_engine::pipeline::{ImageInput, Photo, RequestState};
use gpu_frame::CancelToken;
use gpu_nn::net::fp16::Precision;
use prometheus_client::metrics::gauge::Gauge;

use self::yolo_card::{Card, card};

/// The stored picture: its width shrinks to the square and its height grows to it.
const STORED: (u32, u32) = (1312, 432);
const BUDGET: u64 = 1 << 30;

/// The frame of a decode asked for directly is charged to nobody.
struct Unbudgeted;

impl FrameHold for Unbudgeted {
    fn shrink_to(&mut self, _bytes: u64) {}
}

fn photo_flow(card: Card) -> PhotoFlow<Gpu, GpuBudget> {
    PhotoFlow {
        device: Arc::new(card.gpu),
        budget: GpuBudget::new(1, BUDGET, 5.0, Gauge::default()),
        host: HostDecodeBudget::new(64 << 20, 5.0, Gauge::default()),
        settings: PhotoSettings {
            min_megapixels: 0.0,
            max_megapixels: 100.0,
            decoders: op_config::formats::decoders_of_setting(None).expect("every decoder"),
            budget_bytes: BUDGET,
            budget_wait: Duration::from_secs(5),
            slab_wait: Duration::from_secs(5),
            window: 4 << 20,
            keyed: Arc::new(KeyedRoots::none()),
        },
        metrics: card.metrics,
        colour: ColourStep::new(2, Gauge::default()),
        dictionary: Arc::new(CtcDecoder::from_text("a\n")),
        derived: None,
    }
}

/// A picture no turn or mirror maps onto itself: another ramp in each direction, a colour of its own in
/// the first corner, and fine lines that an unfiltered resample would skip.
fn picture() -> Vec<u8> {
    let (w, h) = STORED;
    let pixel = |x: u32, y: u32| {
        if x < w / 5 && y < h / 3 {
            [230, 40, 30]
        } else if x.is_multiple_of(7) {
            [15, 20, 25]
        } else {
            [40 + x * 180 / w, 40 + y * 180 / h, 200 - x * 90 / w]
        }
    };
    let rows = (0..h).flat_map(|y| (0..w).flat_map(move |x| pixel(x, y)));
    rows.map(|v| u8::try_from(v).expect("a grey level"))
        .collect()
}

/// The picture as a baseline JPEG with `orientation` in its EXIF block; the scan is the same for each.
fn jpeg(orientation: u8) -> Bytes {
    let (width, height) = (STORED.0 as usize, STORED.1 as usize);
    let rows = picture();
    let image = turbojpeg::Image {
        pixels: rows.as_slice(),
        width,
        pitch: width * 3,
        height,
        format: turbojpeg::PixelFormat::RGB,
    };
    let file = turbojpeg::compress(image, 95, turbojpeg::Subsamp::None).expect("a JPEG");
    let exif = [
        b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".as_slice(),
        &[orientation, 0, 0, 0, 0, 0, 0, 0],
    ]
    .concat();
    let length = u16::try_from(exif.len() + 2).expect("a short block");
    let (start, rest) = file.split_at(2);
    Bytes::from([start, &[0xFF, 0xE1], &length.to_be_bytes(), &exif, rest].concat())
}

fn request() -> Arc<RequestState> {
    Arc::new(RequestState::new(RequestClock::start(Instant::now(), 60.0)))
}

/// The pixels the card decodes from `image`, as they are stored: written to the region by a resample to
/// their own size, which copies them.
async fn stored_pixels(device: &Gpu, image: Bytes) -> Vec<u8> {
    let (w, h) = (i64::from(STORED.0), i64::from(STORED.1));
    let bytes = usize::try_from(3 * w * h).expect("a size");
    let copy = Resample {
        roi: [0, 0, w, h],
        size: [w, h],
        window: [0, 0, w, h],
        dst_offset: 0,
        plane: w * h,
        row_stride: w,
        filter: Filter::Antialias,
    };
    let cancel = CancelToken::new();
    let input = device.slice(bytes, Duration::from_secs(5)).await;
    let job = DecodeJob {
        image,
        origin: Origin::Gpu { orientation: 1 },
        size: STORED,
        writes: vec![Write {
            input: input.expect("a slice"),
            fill: None,
            resamples: vec![copy],
            stage: "decode",
        }],
        colour: None,
        hold: Box::new(Unbudgeted),
        keep: None,
        host_hold: None,
        request: request(),
    };
    let decoded = device.decode(job, &cancel).expect("a lane").wait().await;
    let Decoded::Frame { mut inputs, .. } = decoded.expect("the job ran").expect("a decode") else {
        panic!("the card refused the picture");
    };
    let slice = inputs.pop().expect("the slice");
    let read = device.read_back(slice, bytes, &cancel).expect("a thread");
    let (planes, _slice) = read.wait().await.expect("the job ran").expect("a copy");
    square::interleave(&planes)
}

/// The first source pixel and the weights of each of the `SIDE` outputs along an axis of `n` pixels:
/// the antialiased triangle of SAM 3's preparation (a filter as wide as the scale, never narrower than
/// one pixel, centred on the output's middle, the weights made to sum to 1).
fn taps(n: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = n as f64 / f64::from(SIDE);
    let reach = scale.max(1.0);
    let of_output = |i: u32| {
        let centre = scale * (f64::from(i) + 0.5);
        let first = (centre - reach + 0.5).floor().max(0.0) as usize;
        let last = ((centre + reach + 0.5).floor() as usize).min(n);
        let raw: Vec<f64> = (first..last)
            .map(|x| (1.0 - ((x as f64 + 0.5 - centre) / reach).abs()).max(0.0))
            .collect();
        let sum: f64 = raw.iter().sum();
        (first, raw.iter().map(|w| w / sum).collect())
    };
    (0..SIDE).map(of_output).collect()
}

/// The upright `w x h` picture squeezed to the square, columns first.
fn squeezed(upright: &[u8], (w, h): (u32, u32)) -> Vec<f64> {
    let (w, h) = (w as usize, h as usize);
    let (columns, rows) = (taps(w), taps(h));
    let width = columns.len();
    let mut across = Vec::with_capacity(3 * h * width);
    for y in 0..h {
        for (first, weights) in &columns {
            for c in 0..3 {
                let read = |(k, weight): (usize, &f64)| {
                    weight * f64::from(upright[3 * (y * w + first + k) + c])
                };
                across.push(weights.iter().enumerate().map(read).sum::<f64>());
            }
        }
    }
    let mut out = Vec::with_capacity(3 * width * rows.len());
    for (first, weights) in &rows {
        for at in 0..3 * width {
            let read = |(k, weight): (usize, &f64)| weight * across[3 * width * (first + k) + at];
            out.push(weights.iter().enumerate().map(read).sum::<f64>());
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
async fn the_square_of_each_orientation_is_the_displayed_picture_to_one_grey_level() {
    gpu_parity::inputs::require_gpu_switch();
    let models = tempfile::tempdir().expect("a repository of no model");
    let flow = photo_flow(card(models.path(), Precision::Fp32));
    let stored = stored_pixels(&flow.device, jpeg(1)).await;
    for orientation in 1..=8_u8 {
        let photo = Photo {
            image: ImageInput::Bytes(jpeg(orientation)),
            plan: square::alone(u32::MAX),
            boxes: None,
            derived: None,
            request: request(),
        };
        let answer = flow.process(photo).await.expect("an answer");
        let route = (answer.status.as_str(), answer.decode_route.as_str());
        assert_eq!(route, ("ok", "gpu"), "orientation {orientation}");
        let got = answer.square.expect("a square");
        let (upright, w, h) = orient_host(&stored, STORED.0, STORED.1, u32::from(orientation));
        assert_eq!(got.display, (w, h), "orientation {orientation}");
        let want = squeezed(&upright, (w, h));
        assert_eq!(got.rgb.len(), want.len(), "orientation {orientation}");
        let (at, off) = got
            .rgb
            .iter()
            .zip(&want)
            .map(|(got, want)| (f64::from(*got) - want.round()).abs())
            .enumerate()
            .fold(
                (0, 0.0),
                |worst, (at, off)| {
                    if off > worst.1 { (at, off) } else { worst }
                },
            );
        assert!(
            off <= 1.0,
            "orientation {orientation}: byte {at} is {} and not {}",
            got.rgb[at],
            want[at]
        );
    }
    assert_eq!(flow.host.bytes_in_use(), 0, "every square was given back");
}
