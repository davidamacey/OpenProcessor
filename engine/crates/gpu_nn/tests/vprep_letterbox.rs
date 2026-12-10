//! The host form of the letterbox kernel against the golden canvases of `prep.cu`'s cubin; planted
//! defects must each leave the golden.

#[path = "common/letterbox_cases.rs"]
mod letterbox_cases;
#[path = "common/vprep_cases.rs"]
#[expect(
    dead_code,
    reason = "shared with the conversion tests; this one uses only the noise"
)]
mod vprep_cases;

use gpu_nn::reference::vprep::{Canvas, letterbox};

use letterbox_cases::{Blob, Letterbox, cases};
use vprep_cases::noise;

fn frame(c: &Letterbox) -> Vec<u8> {
    noise(c.frame_size.0 * c.frame_size.1 * 3, c.seed)
}

#[test]
fn the_host_form_reproduces_every_canvas_of_the_old_cubin() {
    let all = cases();
    assert_eq!(all.len(), 8);
    for (n, c) in all.iter().enumerate() {
        assert_eq!(
            letterbox(&frame(c), c.frame_size, &c.canvas()),
            c.canvas,
            "case {n}"
        );
    }
}

#[test]
fn the_fixture_reaches_the_fill_a_window_off_the_frame_and_wide_filters() {
    let all = cases();
    assert!(
        all.iter()
            .any(|c| c.window[2] < c.canvas_size.0 || c.window[3] < c.canvas_size.1)
    );
    assert!(all.iter().any(|c| c.roi.iter().any(|v| *v != 0)));
    assert!(all.iter().any(|c| c.x.kmax > 4 || c.y.kmax > 4));
    assert!(all.iter().any(|c| c.canvas_size.0 != c.canvas_size.1));
}

#[test]
fn a_changed_weight_a_changed_fill_and_a_moved_window_leave_the_golden() {
    let all = cases();
    for (n, c) in all.iter().enumerate() {
        let f = frame(c);
        let mut x = Blob {
            bytes: c.x.bytes.clone(),
            n: c.x.n,
            kmax: c.x.kmax,
        };
        // The largest weight of the middle column, raised by a quarter.
        let mid = x.n / 2;
        let k = (0..x.view().count(mid))
            .max_by(|a, b| {
                x.view()
                    .weight(mid, *a)
                    .total_cmp(&x.view().weight(mid, *b))
            })
            .expect("a weight");
        let at = 8 * x.n + 4 * (mid * x.kmax + k);
        let raised = x.view().weight(mid, k) + 0.25;
        x.bytes[at..at + 4].copy_from_slice(&raised.to_le_bytes());
        let raised_set = Canvas {
            x: x.view(),
            ..c.canvas()
        };
        assert_ne!(
            letterbox(&f, c.frame_size, &raised_set),
            c.canvas,
            "case {n}: weight"
        );
        let mut other = c.canvas();
        other.fill = c.fill ^ 0x55;
        let mut moved = c.canvas();
        moved.roi[0] += 1;
        assert_ne!(
            letterbox(&f, c.frame_size, &moved),
            c.canvas,
            "case {n}: roi"
        );
        if c.window[2] < c.canvas_size.0 || c.window[3] < c.canvas_size.1 {
            assert_ne!(
                letterbox(&f, c.frame_size, &other),
                c.canvas,
                "case {n}: fill"
            );
        }
    }
}
