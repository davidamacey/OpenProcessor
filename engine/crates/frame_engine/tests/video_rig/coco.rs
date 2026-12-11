//! COCO val2017 through the video prep path: each image becomes an NV12 picture on the card (full
//! range Rec. 601, the JPEG's own YCbCr, 4:2:0 by 2x2 means), goes through the video convert into a
//! ring slot and meets the object detector with the video's letterbox, as a decoded video frame
//! does. One JSON line per image for `scripts/research/video/video_prep_coco.py score`.
#![allow(
    dead_code,
    reason = "each test binary uses its own part of this module"
)]

use std::io::Write;
use std::path::Path;

use frame_engine::video::analyser::AnalyserConfig;
use frame_engine::video::card::GpuPixels;
use frame_engine::video::sampling::{FrameSize, frame_geometry};
use gpu_frame::{Context, DeviceCap, DeviceRange, FramePool, Stream};
use gpu_video::session::{ColourSpec, DecodedFrame, Matrix, PixelFormat, Rect};
use serde_json::json;

use super::detections::{Cuda, native_detections};
use super::shown::Shown;

/// An RGB image (even width and height) as NV12: a luma plane, then interleaved Cb and Cr at half
/// size, full range (JFIF: ITU-T T.871 section 7).
#[must_use]
pub fn rgb_to_nv12(rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    let px = |x: usize, y: usize| {
        let i = (y * width + x) * 3;
        (
            f64::from(rgb[i]),
            f64::from(rgb[i + 1]),
            f64::from(rgb[i + 2]),
        )
    };
    let byte = |v: f64| v.round().clamp(0.0, 255.0) as u8;
    let mut out = Vec::with_capacity(width * height * 3 / 2);
    for y in 0..height {
        for x in 0..width {
            let (r, g, b) = px(x, y);
            out.push(byte(0.114f64.mul_add(b, 0.299f64.mul_add(r, 0.587 * g))));
        }
    }
    for y in (0..height).step_by(2) {
        for x in (0..width).step_by(2) {
            let mut cb = 0.0;
            let mut cr = 0.0;
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (r, g, b) = px(x + dx, y + dy);
                cb += 128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b;
                cr += 128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b;
            }
            out.push(byte(cb / 4.0));
            out.push(byte(cr / 4.0));
        }
    }
    out
}

/// The detector's object boxes of every image in `list` (paths, one per line), as JSON lines in
/// `out`: `image` (file name), `boxes` (`[x1, y1, x2, y2]`, image pixels, the image cropped to an
/// even size), `scores`, `labels`. The face class is left out (COCO has none).
///
/// # Panics
///
/// When an image cannot be read, decoded or put on the card.
pub fn coco_rows(
    pixels: &mut GpuPixels<Cuda>,
    config: &AnalyserConfig,
    list: &Path,
    out: &mut impl Write,
) -> usize {
    let ctx = Context::new(0).expect("a card");
    let stream = Stream::new(&ctx).expect("stream");
    let pool = FramePool::new(&ctx, DeviceCap::new(256 << 20)).expect("pool");
    let mut shown = Shown::default();
    let paths = std::fs::read_to_string(list).expect("the COCO list");
    let mut images = 0;
    for path in paths
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(Path::new)
    {
        let jpeg = std::fs::read(path).expect("an image");
        let image = turbojpeg::decompress(&jpeg, turbojpeg::PixelFormat::RGB).expect("a JPEG");
        let (w, h) = (image.width & !1, image.height & !1);
        let rgb: Vec<u8> = (0..h)
            .flat_map(|y| &image.pixels[y * image.pitch..y * image.pitch + w * 3])
            .copied()
            .collect();
        let nv12 = rgb_to_nv12(&rgb, w, h);
        let planes = pool.alloc(nv12.len(), &stream).expect("alloc");
        stream.copy_from_host(&planes, 0, &nv12).expect("upload");
        stream.synchronize().expect("upload done");
        let size = FrameSize {
            width: u32::try_from(w).expect("width"),
            height: u32::try_from(h).expect("height"),
        };
        let frame = DecodedFrame {
            pts_us: 0,
            format: PixelFormat::Nv12,
            coded_width: size.width,
            coded_height: size.height,
            display: Rect {
                left: 0,
                top: 0,
                right: size.width,
                bottom: size.height,
            },
            colour: ColourSpec {
                matrix: Matrix::Bt601,
                full_range: true,
            },
            luma_ptr: planes.device_addr(),
            pitch: w,
            ready_event: 0,
            decode_surfaces: 0,
        };
        let geometry = frame_geometry((0, 0, size.width, size.height), size, 0);
        shown
            .load(pixels, &frame, &geometry)
            .expect("the video convert");
        let classes = config.labels.len();
        let objects: Vec<_> = native_detections(pixels, shown.frame(), config, geometry.shown)
            .into_iter()
            .filter_map(|(c, s, b)| {
                let label = config.labels.get(usize::try_from(c).ok()?)?;
                Some((label.clone(), s, b))
            })
            .collect();
        debug_assert!(objects.len() <= classes.max(1) * 300);
        let name = path.file_name().and_then(|n| n.to_str()).expect("a name");
        let row = json!({
            "image": name,
            "boxes": objects.iter().map(|o| o.2).collect::<Vec<_>>(),
            "scores": objects.iter().map(|o| o.1).collect::<Vec<_>>(),
            "labels": objects.iter().map(|o| &o.0).collect::<Vec<_>>(),
        });
        writeln!(out, "{row}").expect("write a row");
        images += 1;
    }
    images
}
