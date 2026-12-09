//! The lowered programs on the host runner against the FP32 reference, at every stage of every
//! committed input, plus batch invariance, the memory plan and the output decoders.

mod common;

use common::{Golden, error, image, rows_to_chw, stage, tiny_det, tiny_rec};
use ppocr_rs::decode::{best_classes, unshuffle_map};
use ppocr_rs::exec::HostSession;
use ppocr_rs::graph::{Lowered, PAD_LOGIT, lower_det, lower_rec};
use ppocr_rs::plan;
use ppocr_rs::reference::{det_forward, rec_forward};
use ppocr_rs::weights::Checkpoint;

/// The lowered and the reference agree to the order of the last bits of a long sum.
const AGREE: f32 = 2e-5;

/// One image's rows of the stage `name`: `[pixel][c]`, and the stage's channels.
fn rows_of(
    lowered: &Lowered,
    name: &str,
    ckpt: &Checkpoint,
    (planes, batch, n): (&[u8], usize, usize),
) -> (Vec<f32>, usize) {
    let (cut, st) = lowered.stopped_at(name).expect("a stage");
    let session = HostSession::new(cut, ckpt).expect("a session");
    let out = session.run(batch, planes).expect("a run");
    let b = session.program().buffers[st.view.buf.0 as usize];
    let per = b.rows * b.c;
    let one = &out[n * per..(n + 1) * per];
    let pixels = st.hw.0 * st.hw.1;
    let mut rows = Vec::with_capacity(pixels * st.view.c);
    for p in 0..pixels {
        rows.extend_from_slice(&one[p * b.c + st.view.c_off..p * b.c + st.view.c_off + st.view.c]);
    }
    (rows, st.view.c)
}

#[test]
fn the_lowered_detector_equals_the_reference_at_every_stage_of_every_shape() {
    let (_, spec, ckpt) = tiny_det();
    let golden = Golden::open("tiny_det");
    for case in ["a0", "b0", "c0"] {
        let (planes, hw) = golden.input(case);
        let lowered = lower_det(&spec, hw).expect("a bucket");
        lowered.program.validate().expect("a valid program");
        let want = det_forward(&spec, &ckpt, &image(&planes, hw, &spec.input)).expect("a forward");
        let mut compared = 0;
        for name in lowered.stages.keys().filter(|n| *n != "map") {
            let (rows, c) = rows_of(&lowered, name, &ckpt, (&planes, 1, 0));
            let got = rows_to_chw(&rows, c, (0, c));
            let e = error(&got, stage(&want, name));
            assert!(e < AGREE, "{case}/{name}: {e}");
            compared += 1;
        }
        assert_eq!(compared, 28, "{case}");
        // The map: sixteen phases per cell, put in place, against the reference's pixels.
        let (cells, _) = rows_of(&lowered, "map", &ckpt, (&planes, 1, 0));
        let map = unshuffle_map(&cells, hw);
        let e = error(&map, stage(&want, "map"));
        assert!(e < AGREE, "{case}/map: {e}");
    }
}

#[test]
fn the_lowered_recogniser_equals_the_reference_at_every_stage_of_every_width() {
    let (_, spec, ckpt) = tiny_rec();
    let golden = Golden::open("tiny_rec");
    for case in ["a0", "b0", "c0"] {
        let (planes, hw) = golden.input(case);
        let lowered = lower_rec(&spec, hw.1).expect("a bucket");
        lowered.program.validate().expect("a valid program");
        let want = rec_forward(&spec, &ckpt, &image(&planes, hw, &spec.input)).expect("a forward");
        for name in lowered.stages.keys() {
            let (rows, c) = rows_of(&lowered, name, &ckpt, (&planes, 1, 0));
            let reference = stage(&want, name);
            let token_rows =
                name.starts_with("layer") || matches!(name.as_str(), "tokens" | "features");
            let got = if token_rows {
                rows
            } else if matches!(name.as_str(), "logits" | "probabilities") {
                // The padded classes are not the reference's; they are checked below.
                let pad = spec.padded_classes();
                rows.chunks(pad)
                    .flat_map(|r| r[..spec.classes].to_vec())
                    .collect()
            } else {
                // The maps: the reference keeps `[c][h][w]`, the program `[pixel][c]`.
                rows_to_chw(&rows, c, (0, c))
            };
            let e = error(&got, reference);
            assert!(e < AGREE, "{case}/{name}: {e}");
        }
        let (logits, _) = rows_of(&lowered, "logits", &ckpt, (&planes, 1, 0));
        let (probs, _) = rows_of(&lowered, "probabilities", &ckpt, (&planes, 1, 0));
        let pad = spec.padded_classes();
        assert!(pad > spec.classes || spec.classes % 4 == 0);
        for (l, p) in logits.chunks(pad).zip(probs.chunks(pad)) {
            assert!(l[spec.classes..].iter().all(|v| *v == PAD_LOGIT));
            assert!(p[spec.classes..].iter().all(|v| *v == 0.0));
            assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }
}

#[test]
fn the_recogniser_reads_the_same_classes_as_the_reference() {
    let (_, spec, ckpt) = tiny_rec();
    let golden = Golden::open("tiny_rec");
    for case in ["a0", "a1", "b0", "c0"] {
        let (planes, hw) = golden.input(case);
        let lowered = lower_rec(&spec, hw.1).expect("a bucket");
        let session = HostSession::new(lowered, &ckpt).expect("a session");
        let out = session.run(1, &planes).expect("a run");
        let pad = spec.padded_classes();
        let (indices, scores) = best_classes(&out, (spec.classes, pad));
        let (want, _) = golden.f32(&format!("{case}/probabilities"));
        let (want_i, want_s) = best_classes(&want, (spec.classes, spec.classes));
        assert_eq!(indices, want_i, "{case}");
        for (a, b) in scores.iter().zip(&want_s) {
            assert!((a - b).abs() < 1e-5, "{case}: {a} against {b}");
        }
    }
}

#[test]
fn a_batch_gives_each_image_the_bits_it_gives_alone() {
    let (_, spec, ckpt) = tiny_det();
    let golden = Golden::open("tiny_det");
    let (a, hw) = golden.input("a0");
    let (b, _) = golden.input("a1");
    let lowered = lower_det(&spec, hw).expect("a bucket");
    let session = HostSession::new(lowered, &ckpt).expect("a session");
    let alone: Vec<Vec<f32>> = [&a, &b]
        .iter()
        .map(|p| session.run(1, p).expect("a run"))
        .collect();
    let both = session
        .run(2, &[a.as_slice(), b.as_slice()].concat())
        .expect("a run");
    let half = both.len() / 2;
    for (n, one) in alone.iter().enumerate() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&both[n * half..(n + 1) * half]),
            bits(one),
            "image {n}"
        );
    }
    assert_ne!(alone[0], alone[1], "the two inputs give different maps");

    let (_, rspec, rckpt) = tiny_rec();
    let rgolden = Golden::open("tiny_rec");
    let (ra, rhw) = rgolden.input("a0");
    let (rb, _) = rgolden.input("a1");
    let rsession =
        HostSession::new(lower_rec(&rspec, rhw.1).expect("a bucket"), &rckpt).expect("a session");
    let singles: Vec<Vec<f32>> = [&ra, &rb]
        .iter()
        .map(|p| rsession.run(1, p).expect("a run"))
        .collect();
    let pair = rsession
        .run(2, &[ra.as_slice(), rb.as_slice()].concat())
        .expect("a run");
    let half = pair.len() / 2;
    for (n, one) in singles.iter().enumerate() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&pair[n * half..(n + 1) * half]), bits(one), "line {n}");
    }
}

#[test]
fn the_memory_plan_reuses_buffers_and_grows_with_the_batch() {
    let (_, spec, _) = tiny_det();
    let lowered = lower_det(&spec, (64, 96)).expect("a bucket");
    let p = &lowered.program;
    let all: u64 = (0..p.buffers.len())
        .map(|i| p.buffer_bytes(gpu_nn::net::BufferId(i as u32), 1))
        .sum();
    let one = plan::arena(p, 1).expect("a plan").total_bytes;
    let four = plan::arena(p, 4).expect("a plan").total_bytes;
    assert!(one < all, "{one} bytes of arena for {all} bytes of buffers");
    assert!(four > 3 * one && four <= 4 * one + 4096);
}

#[test]
fn the_detector_program_has_the_steps_of_the_card() {
    use gpu_nn::net::{ConvKind, Step};
    use gpu_nn::shape::{Activation, WindowMode};
    let (_, spec, _) = tiny_det();
    let p = lower_det(&spec, (64, 96)).expect("a bucket").program;
    let count = |f: fn(&Step) -> bool| p.steps.iter().filter(|s| f(s)).count();
    // The 3-channel normalising first layer is the program's only one.
    assert_eq!(count(|s| matches!(s, Step::First(_))), 1);
    // The stem's pool, as a window padded at the end.
    assert!(
        p.steps.iter().any(
            |s| matches!(s, Step::Window(w) if w.mode == WindowMode::Max && w.pad_end == (1, 1))
        )
    );
    // Seven blocks: seven GELUs, one squeeze-excite gate each for the four with one.
    assert_eq!(count(|s| matches!(s, Step::Gelu(_))), 7);
    assert_eq!(count(|s| matches!(s, Step::ChannelScale(_))), 4);
    assert!(
        p.steps
            .iter()
            .any(|s| matches!(s, Step::Conv(c) if c.act == Activation::HardSigmoid))
    );
    // The two transposed convolutions are 1 x 1 phases: 1 + 4 convolutions that end in a sigmoid map.
    assert_eq!(
        count(|s| matches!(s, Step::Conv(c) if c.act == Activation::Sigmoid)),
        4
    );
    // Three upsample chains into the joined map: 3 + 2 + 1 steps, and the three of the pyramid.
    assert_eq!(count(|s| matches!(s, Step::Upsample2(_))), 6 + 3);
    // The neck's 9 x 9 convolutions are depthwise.
    assert!(
        p.steps
            .iter()
            .any(|s| matches!(s, Step::Conv(c) if c.kind == ConvKind::Depthwise && c.k == 9))
    );
}

#[test]
fn the_recogniser_program_has_the_steps_of_the_card() {
    use gpu_nn::net::Step;
    use gpu_nn::shape::WindowMode;
    let (_, spec, _) = tiny_rec();
    let p = lower_rec(&spec, 72).expect("a bucket").program;
    let windows: Vec<_> = p
        .steps
        .iter()
        .filter_map(|s| {
            if let Step::Window(w) = s {
                Some(*w)
            } else {
                None
            }
        })
        .collect();
    // The stem's pool, two row picks (the blocks at stride (2, 1)) and the 3 x 2 mean.
    assert_eq!(windows.len(), 4);
    assert_eq!(
        windows
            .iter()
            .filter(|w| w.stride == (2, 1) && w.window == (1, 1))
            .count(),
        2
    );
    assert!(
        windows
            .iter()
            .any(|w| w.mode == WindowMode::Mean && w.window == (3, 2))
    );
    assert_eq!(
        p.steps
            .iter()
            .filter(|s| matches!(s, Step::Sdpa(_)))
            .count(),
        2
    );
    assert_eq!(
        p.steps
            .iter()
            .filter(|s| matches!(s, Step::LayerNorm(_)))
            .count(),
        5
    );
    assert!(matches!(p.steps.last(), Some(Step::Softmax(_))));
}
