//! The descriptor words of a video frame's canvases against what the two-pass path wrote: the
//! window each resample covers (from its destination byte), the fill, the roi and the weight sets.

use super::*;
use crate::branches::{InputSpec, detect, faces};
use crate::geometry::letterbox_rect;
use crate::kernels::Resample;

/// A weight set at a made-up address: the host test names addresses, it reads none.
#[derive(Debug)]
struct At(u64);

impl DeviceRange for At {
    fn device_addr(&self) -> u64 {
        self.0
    }

    fn byte_len(&self) -> usize {
        usize::MAX
    }
}

fn set(address: u64, n: usize, kmax: usize) -> Arc<WeightSet<At>> {
    Arc::new(WeightSet {
        n,
        kmax,
        lo: 0,
        hi: 0,
        bytes: 0,
        buf: At(address),
    })
}

/// The pair of sets the resample's window needs: columns, then rows.
fn pair(r: &Resample, base: u64) -> [Arc<WeightSet<At>>; 2] {
    let (ww, wh) = (r.window[2] as usize, r.window[3] as usize);
    [set(base, ww, 3), set(base + 4096, wh, 5)]
}

fn call<'a>(input: &'a InputSpec, resamples: &'a [Resample], fill: u8) -> DeviceCall<'a> {
    DeviceCall {
        model: "m",
        input,
        fill,
        resamples,
        outputs: &[],
    }
}

const SLOT: u64 = 0x7000_0000;

#[test]
fn an_object_canvas_is_the_letterbox_window_on_the_fill() {
    for (w, h) in [
        (1920, 1080),
        (1080, 1920),
        (1000, 1000),
        (1281, 721),
        (3840, 2160),
    ] {
        let c = detect::canvas(640, 114, w, h).expect("a canvas");
        let sets = [pair(&c.resample, 0x1000)];
        let plans = canvas_plans(
            &call(&c.input, std::slice::from_ref(&c.resample), c.fill),
            SLOT,
            &sets,
        )
        .expect("a canvas plan");
        let lb = letterbox_rect(i64::from(w), i64::from(h), 640, 640).expect("geometry");
        assert_eq!(plans.len(), 1);
        let p = plans[0];
        assert_eq!((p.dst, p.plane_stride), (SLOT, 640 * 640), "{w}x{h}");
        assert_eq!((p.width, p.height, p.fill), (640, 640, 114), "{w}x{h}");
        assert_eq!(
            p.window.map(i64::from),
            [lb.left, lb.top, lb.new_w, lb.new_h],
            "{w}x{h}"
        );
        assert_eq!(p.roi, [0, 0]);
        assert_eq!((p.x.address, i64::from(p.x.n)), (0x1000, lb.new_w));
        assert_eq!((p.y.address, i64::from(p.y.n)), (0x1000 + 4096, lb.new_h));
    }
}

#[test]
fn a_rect_canvas_keeps_its_two_sides() {
    let c = detect::canvas_rect(640, 384, 114, 1920, 1080).expect("a canvas");
    let sets = [pair(&c.resample, 0x1000)];
    let plans = canvas_plans(
        &call(&c.input, std::slice::from_ref(&c.resample), c.fill),
        SLOT,
        &sets,
    )
    .expect("a canvas plan");
    let lb = letterbox_rect(1920, 1080, 640, 384).expect("geometry");
    assert_eq!((plans[0].width, plans[0].height), (640, 384));
    assert_eq!(plans[0].plane_stride, 640 * 384);
    assert_eq!(
        plans[0].window.map(i64::from),
        [lb.left, lb.top, lb.new_w, lb.new_h]
    );
}

#[test]
fn the_faces_whole_frame_pass_sits_at_the_top_left_on_a_zero_fill() {
    let call_of = faces::rect_call(1920, 1080, 640, 384).expect("a face call");
    let sets = [pair(&call_of.resamples[0], 0x2000)];
    let plans = canvas_plans(&call(&call_of.input, &call_of.resamples, 0), SLOT, &sets)
        .expect("a canvas plan");
    let r = &call_of.resamples[0];
    assert_eq!(plans[0].window.map(i64::from)[..2], [0, 0]);
    assert_eq!(plans[0].window.map(i64::from)[2..], r.window[2..]);
    assert_eq!(plans[0].fill, 0);
}

#[test]
fn a_call_of_several_passes_makes_one_canvas_per_batch_element() {
    let c = faces::rect_call(1920, 1080, 640, 384).expect("a face call");
    let canvas = 3 * 640 * 384;
    let mut passes = vec![c.resamples[0]; 3];
    for (i, r) in passes.iter_mut().enumerate() {
        r.dst_offset = i * canvas;
    }
    let input = InputSpec {
        name: c.input.name,
        shape: [3, 3, 384, 640],
    };
    let sets: Vec<_> = passes
        .iter()
        .enumerate()
        .map(|(i, r)| pair(r, 0x1000 * (i as u64 + 1)))
        .collect();
    let plans = canvas_plans(&call(&input, &passes, 0), SLOT, &sets).expect("three canvases");
    for (i, p) in plans.iter().enumerate() {
        assert_eq!(p.dst, SLOT + (i * canvas) as u64);
        assert_eq!(p.x.address, 0x1000 * (i as u64 + 1));
    }
}

fn one_canvas() -> (InputSpec, Resample) {
    let c = detect::canvas(640, 114, 1920, 1080).expect("a canvas");
    (c.input, c.resample)
}

fn refuses(input: &InputSpec, resamples: &[Resample]) -> bool {
    let sets: Vec<_> = resamples.iter().map(|r| pair(r, 0x1000)).collect();
    canvas_plans(&call(input, resamples, 0), SLOT, &sets).is_err()
}

#[test]
fn an_input_that_is_not_whole_canvases_is_refused() {
    let (input, r) = one_canvas();
    assert!(!refuses(&input, &[r]));
    // a single-plane input
    let flat = InputSpec {
        shape: [1, 1, 640, 640],
        ..input
    };
    assert!(refuses(&flat, &[r]));
    // two canvases and one resample: the second would be left unfilled
    let two = InputSpec {
        shape: [2, 3, 640, 640],
        ..input
    };
    assert!(refuses(&two, &[r]));
    // two resamples on one canvas
    assert!(refuses(&input, &[r, r]));
    // the planes written backwards (the OCR detector's BGR input) or rows of another stride
    assert!(refuses(
        &input,
        &[Resample {
            plane: -r.plane,
            ..r
        }]
    ));
    assert!(refuses(
        &input,
        &[Resample {
            row_stride: 641,
            ..r
        }]
    ));
    // a window that leaves its canvas
    let wide = Resample {
        window: [0, 0, 641, r.window[3]],
        ..r
    };
    assert!(refuses(&input, &[wide]));
    // a destination in the second canvas of a one-canvas input
    assert!(refuses(
        &input,
        &[Resample {
            dst_offset: 3 * 640 * 640,
            ..r
        }]
    ));
}

#[test]
fn two_resamples_on_two_canvases_in_either_order_are_accepted_once_each() {
    let (_, r) = one_canvas();
    let canvas = 3 * 640 * 640;
    let second = Resample {
        dst_offset: canvas + r.dst_offset,
        ..r
    };
    let input = InputSpec {
        name: "images",
        shape: [2, 3, 640, 640],
    };
    assert!(!refuses(&input, &[second, r]));
    assert!(refuses(&input, &[r, r]));
}
