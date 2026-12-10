//! Rung 1 of the parity ladder on the CPU (plan section 7): the end-to-end decode alone, on stored
//! heads, bit-identical to Ultralytics' own `Detect.postprocess` (cases `a` and `b`, no ties) and
//! to the ONNX `TopK` rule, ties to the lower index (case `ties`, many equal probabilities across
//! anchors and classes, with the first selection cut inside a tie).
//!
//! The heads (`boxes` `[n, 4, anchors]`, class probabilities `[n, nc, anchors]`) go through the
//! host runner's decode step on arena offsets of the memory plan, as the program runs it.

mod common;

use gpu_nn::net::fp16::Precision;
use gpu_nn::net::host::{Feed, run_with};
use gpu_nn::net::{
    BufferDesc, BufferId, Decode, DecodeBuffers, Program, ProgramInput, RowForm, Step,
};
use gpu_nn::shape::Levels;
use yolors::plan;
use yolors::reference::{Tensor, Weights};

use common::fixtures;

/// `[n, c, a]` to `[n, a, c]`.
fn transpose(t: &Tensor) -> Vec<f32> {
    let (n, c, a) = (t.shape[0], t.shape[1], t.shape[2]);
    let mut out = vec![0.0; t.data.len()];
    for i in 0..n {
        for ch in 0..c {
            for anchor in 0..a {
                out[(i * a + anchor) * c + ch] = t.data[(i * c + ch) * a + anchor];
            }
        }
    }
    out
}

fn program(nc: usize, anchors: usize, k: usize, levels: Levels) -> Program {
    let buffer = |rows, c| BufferDesc { rows, c };
    let buffers = vec![
        buffer(anchors, nc),
        buffer(anchors, 4),
        buffer(anchors, 1),
        buffer(2 * k, 1),
        buffer(k * nc, 1),
        buffer(2 * k, 1),
        buffer(k, 6),
        buffer(2, 1),
        buffer(anchors, 1),
    ];
    let id = |i: u32| BufferId(i);
    let decode = Decode {
        cls: id(0),
        boxes: id(1),
        nc,
        anchors,
        k,
        levels,
        buffers: DecodeBuffers {
            best: id(2),
            best_index: id(8),
            sel1: id(3),
            cand: id(4),
            sel2: id(5),
            rows: id(6),
            scratch: id(7),
        },
        form: RowForm::Boxes,
    };
    Program {
        buffers,
        weights: vec![],
        steps: vec![Step::Decode(decode)],
        input: ProgramInput::Planes { hw: (0, 0) },
        output: id(6),
    }
}

fn decode_case(store: &Weights, case: &str) -> (Vec<f32>, Vec<f32>) {
    let boxes = store.get(&format!("{case}/boxes"));
    let scores = store.get(&format!("{case}/scores"));
    let levels = store.get(&format!("{case}/levels"));
    let (batch, nc, anchors) = (scores.shape[0], scores.shape[1], scores.shape[2]);
    let level = |l: usize| {
        (
            levels.data[3 * l] as usize,
            levels.data[3 * l + 1] as usize,
            levels.data[3 * l + 2],
        )
    };
    let (l0, l1, l2) = (level(0), level(1), level(2));
    let geometry = Levels {
        widths: [l0.1, l1.1, l2.1],
        offsets: [0, l0.0 * l0.1, l0.0 * l0.1 + l1.0 * l1.1],
        strides: [l0.2, l1.2, l2.2],
    };
    let k = 300.min(anchors);
    let p = program(nc, anchors, k, geometry);
    let arena = plan::arena(&p, batch, Precision::Fp32).expect("a plan");
    let (cls, bx) = (transpose(scores), transpose(boxes));
    let feeds = [
        Feed {
            buffer: BufferId(0),
            data: &cls,
        },
        Feed {
            buffer: BufferId(1),
            data: &bx,
        },
    ];
    let rows = run_with(&p, &[], &arena, batch, &[], &feeds).expect("a run");
    (rows, store.get(&format!("{case}/rows")).data.clone())
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn the_decode_is_bit_identical_to_the_module_on_heads_without_ties() {
    let store = Weights::read(&fixtures().join("decode.safetensors")).expect("decode.safetensors");
    for case in ["a", "b"] {
        let (got, want) = decode_case(&store, case);
        assert_eq!(got.len(), want.len(), "case {case}");
        assert_eq!(bits(&got), bits(&want), "case {case}");
    }
}

#[test]
fn ties_go_to_the_lower_index_at_both_selections() {
    let store = Weights::read(&fixtures().join("decode.safetensors")).expect("decode.safetensors");
    let (got, want) = decode_case(&store, "ties");
    assert_eq!(bits(&got), bits(&want));
    // The case is built so the cut falls inside a tie: more anchors than rows and equal scores.
    let scores = store.get("ties/scores");
    assert!(scores.shape[2] > 300, "the first selection must cut");
}

#[test]
fn a_single_image_is_the_same_bits_alone_or_in_a_batch() {
    let store = Weights::read(&fixtures().join("decode.safetensors")).expect("decode.safetensors");
    let (both, _) = decode_case(&store, "b");
    let half = both.len() / 2;
    // The module's first image, decoded alone (the second image's rows are the other half).
    let boxes = store.get("b/boxes");
    let scores = store.get("b/scores");
    let one = |t: &Tensor| {
        let per = t.data.len() / t.shape[0];
        Tensor::new(vec![1, t.shape[1], t.shape[2]], t.data[..per].to_vec())
    };
    let mut single = Weights::new();
    single.insert("b/boxes", one(boxes));
    single.insert("b/scores", one(scores));
    single.insert("b/levels", store.get("b/levels").clone());
    single.insert(
        "b/rows",
        Tensor::new(vec![1, half / 6, 6], both[..half].to_vec()),
    );
    let (alone, _) = decode_case(&single, "b");
    assert_eq!(bits(&alone), bits(&both[..half]));
}
