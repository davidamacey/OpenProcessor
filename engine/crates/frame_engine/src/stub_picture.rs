//! What the decoding stub (`--stub-decode`, see [`crate::stub`]) answers for a real picture: the
//! live harness's stand-in for the model server's answers, made from the pixels.
//!
//! The rules are those of the harness's former Python stand-in for the model server (deleted):
//! one detection over the middle of the letterboxed canvas, and a vector that is an 8x8 grid of
//! mean colours (centred on mid-grey, tiled to the vector width, unit length). So a picture is
//! its own nearest neighbour and pictures of other colours differ. The numbers are not the
//! Python numbers: the resampling here is the stub's own box filter. The photo is decoded by
//! the engine's host decoders ([`crate::host`]) and crops are encoded by the engine's crop
//! encoder ([`crate::branches::crops`]).

use bytes::Bytes;

use crate::branches::crops;
use crate::branches::detect::Detections;
use crate::geometry::{crop_rect, letterbox_geometry, undo_letterbox};
use crate::host;
use crate::pipeline::Tensor;
use crate::scale::Scale;
use crate::stub::detectors::above_floor;
use crate::wire::EnginePlan;
use crate::wire::plan::DetectorSpec;

/// Cells per side of the colour grid.
const GRID: usize = 8;
/// The one detection, as a fraction of the letterboxed canvas (the former stand-in's detection).
const DETECTION: [f64; 4] = [0.2, 0.2, 0.8, 0.8];
const DETECTION_SCORE: f32 = 0.9;
/// The quality of the crop files (the former Python engine's `JPEG_QUALITY`).
const JPEG_QUALITY: u32 = 90;

/// Why a picture could not be answered.
#[derive(Debug, PartialEq, Eq)]
pub enum RenderError {
    /// The bytes are not a picture any host decoder opens: the photo's status is `corrupt`.
    Corrupt,
    /// The stub itself failed (a degenerate size, a JPEG encode): the request fails.
    Engine(String),
}

/// The answers a decoded picture gives, for the outputs that depend on its pixels.
#[derive(Debug)]
pub struct Rendered {
    /// Width and height of the upright frame.
    pub frame: (u32, u32),
    /// The EXIF orientation 1 to 8 the decode applied (answered as `frame`).
    pub orientation: u32,
    /// The one detection, for a plan with a detector and no request boxes.
    pub detections: Option<Detections>,
    whole: Option<Vec<f32>>,
    crops: Vec<Vec<f32>>,
    jpegs: Option<Vec<Bytes>>,
    rows: usize,
    dim: usize,
}

impl Rendered {
    /// The number of crops: the request's boxes, or the detections. A plan whose branches make no
    /// crop output (the region branch) still answers one row per box.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The tensor of `name` when it depends on the picture's pixels, else `None`.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<Tensor> {
        let rows = i64::try_from(self.rows()).ok()?;
        let dim = i64::try_from(self.dim).ok()?;
        match name {
            "whole_embedding" => Some(Tensor::Fp32 {
                shape: vec![dim],
                data: self.whole.clone()?,
            }),
            "crop_embeddings" => Some(Tensor::Fp32 {
                shape: vec![rows, dim],
                data: self.crops.concat(),
            }),
            "crop_jpegs" => Some(Tensor::Bytes(self.jpegs.clone()?)),
            _ => None,
        }
    }
}

/// Decodes `data` and makes every pixel-dependent answer of `plan` at vector width `dim`.
/// `boxes` are the request's stored boxes (normalised `x1, y1, x2, y2`).
///
/// # Errors
///
/// [`RenderError::Corrupt`] when no decoder opens the bytes; [`RenderError::Engine`] for a
/// failure of the stub's own work.
pub fn render(
    data: &[u8],
    plan: &EnginePlan,
    boxes: Option<&[[f64; 4]]>,
    dim: usize,
) -> Result<Rendered, RenderError> {
    let frame = host::decode(data, Scale::ONE).map_err(|_| RenderError::Corrupt)?;
    let size = (frame.width, frame.height);
    let detections = match (boxes, &plan.detector) {
        (None, Some(spec)) => {
            let found = one_detection(spec, size).map_err(RenderError::Engine)?;
            Some(above_floor(found, spec))
        }
        _ => None,
    };
    let rects: Vec<[i64; 4]> = match (boxes, &detections) {
        (Some(boxes), _) => boxes
            .iter()
            .map(|[x1, y1, x2, y2]| {
                let (w, h) = (f64::from(size.0), f64::from(size.1));
                crop_rect(
                    [x1 * w, y1 * h, x2 * w, y2 * h],
                    i64::from(size.0),
                    i64::from(size.1),
                )
            })
            .collect(),
        (None, Some(d)) => d.rects.clone(),
        (None, None) => Vec::new(),
    };
    let width = usize::try_from(size.0).map_err(|e| RenderError::Engine(e.to_string()))?;
    let whole = plan.embed.as_ref().map(|e| {
        let square = centre_square(&frame.rgb, size, e.size);
        grid_vector(&square, e.size, dim)
    });
    let crops = match &plan.crop_embed {
        Some(spec) => rects
            .iter()
            .map(|rect| {
                let pixels = cut(&frame.rgb, width, *rect);
                let canvas = letterboxed(&pixels, rect_size(*rect), spec.size, spec.fill)?;
                Ok(grid_vector(&canvas, spec.size, dim))
            })
            .collect::<Result<Vec<_>, String>>()
            .map_err(RenderError::Engine)?,
        None => Vec::new(),
    };
    let jpegs = if plan.expected_outputs().contains(&"crop_jpegs") {
        Some(encode_all(&frame.rgb, width, &rects).map_err(RenderError::Engine)?)
    } else {
        None
    };
    Ok(Rendered {
        frame: size,
        orientation: frame.frame,
        detections,
        whole,
        crops,
        jpegs,
        rows: rects.len(),
        dim,
    })
}

/// The one box of the former stand-in's detection, in the canvas pixels of the detector's input.
fn one_detection(spec: &DetectorSpec, (w, h): (u32, u32)) -> Result<Detections, String> {
    let lb = letterbox_geometry(i64::from(w), i64::from(h), i64::from(spec.input_size))
        .map_err(|e| format!("stub letterbox: {e}"))?;
    let side = f64::from(spec.input_size);
    let canvas = DETECTION.map(|v| v * side);
    let rect = crop_rect(
        undo_letterbox(canvas, lb.scale, (lb.pad_w, lb.pad_h)),
        i64::from(w),
        i64::from(h),
    );
    Ok(Detections {
        boxes: vec![canvas.map(|v| v as f32)],
        scores: vec![DETECTION_SCORE],
        classes: vec![0],
        rects: vec![rect],
        letterbox: lb,
    })
}

fn rect_size([x1, y1, x2, y2]: [i64; 4]) -> (usize, usize) {
    (
        usize::try_from(x2 - x1).unwrap_or(0),
        usize::try_from(y2 - y1).unwrap_or(0),
    )
}

/// The rows of `rect` (frame pixels, exclusive ends), packed.
fn cut(rgb: &[u8], width: usize, rect: [i64; 4]) -> Vec<u8> {
    let [x1, y1, x2, y2] = rect.map(|v| usize::try_from(v).unwrap_or(0));
    let mut out = Vec::with_capacity((x2 - x1) * (y2 - y1) * 3);
    for y in y1..y2 {
        out.extend_from_slice(&rgb[(y * width + x1) * 3..(y * width + x2) * 3]);
    }
    out
}

fn encode_all(rgb: &[u8], width: usize, rects: &[[i64; 4]]) -> Result<Vec<Bytes>, String> {
    let mut encoder = crops::encoder(JPEG_QUALITY)?;
    rects
        .iter()
        .map(|rect| {
            let (w, h) = rect_size(*rect);
            crops::encode(&mut encoder, &cut(rgb, width, *rect), w, h).map(Bytes::from)
        })
        .collect()
}

/// Box-filter resample of packed RGB: each output pixel is the mean of the source pixels it
/// covers (at least one), so the result is the same every time.
fn resample(src: &[u8], (sw, sh): (usize, usize), (tw, th): (usize, usize)) -> Vec<u8> {
    let mut out = Vec::with_capacity(tw * th * 3);
    for ty in 0..th {
        let (y0, y1) = span(ty, sh, th);
        for tx in 0..tw {
            let (x0, x1) = span(tx, sw, tw);
            let mut sum = [0_u64; 3];
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let at = (sy * sw + sx) * 3;
                    for (c, s) in sum.iter_mut().enumerate() {
                        *s += u64::from(src[at + c]);
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u64;
            out.extend(sum.map(|s| u8::try_from((s + n / 2) / n).unwrap_or(u8::MAX)));
        }
    }
    out
}

/// The source rows `[from, to)` an output index covers when `src` is scaled to `dst`.
fn span(index: usize, src: usize, dst: usize) -> (usize, usize) {
    let from = (index * src / dst).min(src - 1);
    let to = ((index + 1) * src).div_ceil(dst).clamp(from + 1, src);
    (from, to)
}

/// The shorter edge scaled to `side` and the centre square kept (the whole-frame recipe).
fn centre_square(rgb: &[u8], (w, h): (u32, u32), side: u32) -> Vec<u8> {
    let (w, h) = (w as usize, h as usize);
    let m = w.min(h);
    let (left, top) = ((w - m) / 2, (h - m) / 2);
    let square = cut(
        rgb,
        w,
        [left, top, left + m, top + m].map(|v| i64::try_from(v).unwrap_or(0)),
    );
    resample(&square, (m, m), (side as usize, side as usize))
}

/// A crop scaled to fit the `side` square (aspect kept) on a square of `fill`.
fn letterboxed(
    pixels: &[u8],
    (w, h): (usize, usize),
    side: u32,
    fill: u32,
) -> Result<Vec<u8>, String> {
    let lb = letterbox_geometry(w as i64, h as i64, i64::from(side))
        .map_err(|e| format!("stub crop letterbox: {e}"))?;
    let (nw, nh) = (lb.new_w as usize, lb.new_h as usize);
    let fitted = resample(pixels, (w, h), (nw, nh));
    let side = side as usize;
    let mut canvas = vec![u8::try_from(fill).unwrap_or(u8::MAX); side * side * 3];
    let (left, top) = (lb.left as usize, lb.top as usize);
    for row in 0..nh {
        let at = ((top + row) * side + left) * 3;
        canvas[at..at + nw * 3].copy_from_slice(&fitted[row * nw * 3..(row + 1) * nw * 3]);
    }
    Ok(canvas)
}

/// The former stand-in's image embedding for one `side` x `side` RGB picture: the means of an 8x8 grid
/// of cells, channel by channel, minus 128, tiled to `dim` and scaled to unit length.
fn grid_vector(square: &[u8], side: u32, dim: usize) -> Vec<f32> {
    let side = side as usize;
    let mut flat = vec![0.0_f32; 3 * GRID * GRID];
    for gy in 0..GRID {
        let (y0, y1) = span(gy, side, GRID);
        for gx in 0..GRID {
            let (x0, x1) = span(gx, side, GRID);
            let mut sum = [0_u64; 3];
            for y in y0..y1 {
                for x in x0..x1 {
                    for (c, s) in sum.iter_mut().enumerate() {
                        *s += u64::from(square[(y * side + x) * 3 + c]);
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as f32;
            for (c, s) in sum.iter().enumerate() {
                flat[c * GRID * GRID + gy * GRID + gx] = *s as f32 / n - 128.0;
            }
        }
    }
    let mut out: Vec<f32> = (0..dim).map(|i| flat[i % flat.len()]).collect();
    let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut out {
            *v /= norm;
        }
    }
    out
}
