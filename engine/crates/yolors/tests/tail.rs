//! The tail of every head kind (plan 09 section 3.2, card T3a): the host runner on the trunk steps
//! of a program, then on the lowered tail fed the trunk's maps, gives the full program's answer
//! bit for bit, on every committed fixture family and head.

mod common;

use common::{task_dir, task_model};
use gpu_nn::net::host::{self, Feed};
use gpu_nn::net::session::arena_for_batch;
use gpu_nn::net::{BufferDesc, Program, ProgramInput, Step};
use yolors::arch::{Tail, TailError, lower, lower_tail};
use yolors::weights;

/// Every fixture: detect (one-to-one and one-to-many, DFL and not, three and four levels, the
/// original anchor head), segment, pose, oriented boxes and classification.
const MODELS: [&str; 18] = [
    "tiny_detect",
    "tiny_detect11",
    "tiny_detect8",
    "tiny_detect5u",
    "tiny_detect_v5",
    "tiny_detect_v5_focus",
    "tiny_detect8_p6",
    "tiny_detect5u_p6",
    "tiny_detect_v5_p6",
    "tiny_detect_wide_cls",
    "tiny_seg26",
    "tiny_seg11",
    "tiny_pose26",
    "tiny_pose11",
    "tiny_obb26",
    "tiny_obb11",
    "tiny_cls26",
    "tiny_cls11",
];
const BATCH: usize = 2;
const HW: (usize, usize) = (64, 64);

struct Case {
    program: Program,
    weights: Vec<Vec<f32>>,
    input: Vec<u8>,
}

fn case(name: &str) -> Case {
    let (manifest, spec) = task_model(name);
    let lowered = lower(&spec, HW).expect("lowers");
    let loaded = weights::load(&task_dir(name), &manifest, &lowered.weights).expect("weights");
    // A fixed pseudo-random image pair: the claim is equality of two ways of running one program.
    let mut state = 0x9e37_79b9_u32;
    let input = (0..BATCH * 3 * HW.0 * HW.1)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect();
    Case {
        program: lowered.program,
        weights: loaded,
        input,
    }
}

fn is_network(step: &Step) -> bool {
    matches!(
        step,
        Step::First(_)
            | Step::Conv(_)
            | Step::MaxPool5(_)
            | Step::MaxBlur(_)
            | Step::Window(_)
            | Step::Upsample2(_)
            | Step::Attn(_)
            | Step::ConvT2(_)
            | Step::GlobalPool(_)
            | Step::Linear(_)
    )
}

fn run_full(c: &Case) -> Vec<f32> {
    let arena = arena_for_batch(&c.program, BATCH).expect("a plan");
    host::run(&c.program, &c.weights, &arena, BATCH, &c.input).expect("the full program runs")
}

/// The trunk's values of every map: the trunk steps with the map as the output.
fn trunk_maps(c: &Case, tail: &Tail) -> Vec<Vec<f32>> {
    tail.maps
        .iter()
        .map(|map| {
            // The host runner checks every declared buffer against the arena: declare only the
            // trunk's own, as the tail does for its own.
            let steps = c.program.steps[..tail.cut].to_vec();
            let touched: Vec<u32> = steps.iter().flat_map(Step::buffers).map(|b| b.0).collect();
            let buffers = c
                .program
                .buffers
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    if touched.contains(&(i as u32)) {
                        *b
                    } else {
                        BufferDesc { rows: 0, c: 0 }
                    }
                })
                .collect();
            let trunk = Program {
                steps,
                buffers,
                output: *map,
                ..c.program.clone()
            };
            let arena = arena_for_batch(&trunk, BATCH).expect("a plan");
            host::run(&trunk, &c.weights, &arena, BATCH, &c.input).expect("the trunk runs")
        })
        .collect()
}

fn run_tail(c: &Case, tail: &Tail, maps: &[Vec<f32>]) -> Vec<f32> {
    let arena = arena_for_batch(&tail.program, BATCH).expect("a plan");
    let feeds: Vec<Feed<'_>> = tail
        .maps
        .iter()
        .zip(maps)
        .map(|(buffer, data)| Feed {
            buffer: *buffer,
            data,
        })
        .collect();
    host::run_with(
        &tail.program,
        &tail.weights(&c.weights),
        &arena,
        BATCH,
        &[],
        &feeds,
    )
    .expect("the tail runs")
}

#[test]
fn the_tail_holds_no_network_step_and_the_trunk_all_of_them() {
    for name in MODELS {
        let c = case(name);
        let tail = lower_tail(&c.program).expect(name);
        assert!(tail.cut > 0, "{name}: the trunk is not empty");
        assert_eq!(tail.program.steps, c.program.steps[tail.cut..], "{name}");
        assert!(
            !tail.program.steps.iter().any(is_network),
            "{name}: a network step in the tail"
        );
        assert!(
            c.program.steps[..tail.cut].iter().all(|s| !matches!(
                s,
                Step::Decode(_) | Step::Nms(_) | Step::BoxDecode(_) | Step::Dfl(_)
            )),
            "{name}: a head step in the trunk"
        );
        assert!(
            matches!(tail.program.input, ProgramInput::Maps(_)),
            "{name}"
        );
        assert!(!tail.maps.is_empty() && tail.maps.len() <= 8, "{name}");
    }
}

#[test]
fn only_the_buffers_the_tail_touches_keep_their_size_and_only_its_weights_are_declared() {
    for name in MODELS {
        let c = case(name);
        let tail = lower_tail(&c.program).expect(name);
        let touched: Vec<u32> = tail
            .program
            .steps
            .iter()
            .flat_map(Step::buffers)
            .map(|b| b.0)
            .collect();
        for (i, (kept, full)) in tail
            .program
            .buffers
            .iter()
            .zip(&c.program.buffers)
            .enumerate()
        {
            if touched.contains(&(i as u32)) {
                assert_eq!(kept, full, "{name}: buffer {i}");
            } else {
                assert_eq!((kept.rows, kept.c), (0, 0), "{name}: buffer {i}");
            }
        }
        let weights = tail.weights(&c.weights);
        assert_eq!(weights.len(), c.weights.len(), "{name}");
        for (i, (w, d)) in weights.iter().zip(&tail.program.weights).enumerate() {
            assert_eq!(w.len(), d.len, "{name}: weight {i}");
        }
    }
}

#[test]
fn the_trunk_then_the_tail_equals_the_full_program_bit_for_bit() {
    let mut compared = 0;
    for name in MODELS {
        let c = case(name);
        let tail = lower_tail(&c.program).expect(name);
        let want = run_full(&c);
        let maps = trunk_maps(&c, &tail);
        let got = run_tail(&c, &tail, &maps);
        assert_eq!(got.len(), want.len(), "{name}");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "{name}: value {i}");
        }
        compared += got.len();
    }
    assert!(compared > 10_000, "{compared} values compared");
}

/// The equality above covers the key points only if their map reaches the answers: with other values
/// in that one map, the rows of a pose head differ.
#[test]
fn a_pose_tail_makes_its_answers_from_the_key_point_map() {
    for name in ["tiny_pose26", "tiny_pose11"] {
        let c = case(name);
        let tail = lower_tail(&c.program).expect(name);
        let raw = tail
            .program
            .steps
            .iter()
            .find_map(|step| match step {
                Step::Keypoints(k) => Some(k.raw),
                _ => None,
            })
            .expect("a key-point decode");
        let at = tail
            .maps
            .iter()
            .position(|map| *map == raw)
            .expect("the key-point map is fed");
        let mut maps = trunk_maps(&c, &tail);
        let want = run_tail(&c, &tail, &maps);
        for value in &mut maps[at] {
            *value += 1.0;
        }
        assert_ne!(run_tail(&c, &tail, &maps), want, "{name}");
    }
}

/// As for the key points: the equality covers the angles only if their map reaches the answers.
#[test]
fn an_oriented_tail_makes_its_answers_from_the_angle_map() {
    for name in ["tiny_obb26", "tiny_obb11"] {
        let c = case(name);
        let tail = lower_tail(&c.program).expect(name);
        let angle = tail
            .program
            .steps
            .iter()
            .find_map(|step| match step {
                Step::ObbDecode(o) => Some(o.angle),
                _ => None,
            })
            .expect("an oriented decode");
        let at = tail
            .maps
            .iter()
            .position(|map| *map == angle)
            .expect("the angle map is fed");
        let mut maps = trunk_maps(&c, &tail);
        let want = run_tail(&c, &tail, &maps);
        for value in &mut maps[at] {
            *value += 1.0;
        }
        assert_ne!(run_tail(&c, &tail, &maps), want, "{name}");
    }
}

const CLASSIFIERS: [&str; 2] = ["tiny_cls26", "tiny_cls11"];

/// A classifier's pool and linear layer are the trunk's (an engine runs them), so its tail is the
/// softmax alone, fed the logits. The padding columns of its probabilities are exactly zero.
#[test]
fn a_classifier_tail_is_one_softmax_over_its_logits() {
    for name in CLASSIFIERS {
        let c = case(name);
        let tail = lower_tail(&c.program).expect(name);
        assert!(
            matches!(tail.program.steps[..], [Step::Softmax(_)]),
            "{name}: {:?}",
            tail.program.steps
        );
        assert!(tail.program.weights.iter().all(|w| w.len == 0), "{name}");
        assert_eq!(tail.maps.len(), 1, "{name}");
        let classes = task_model(name).1.class_names.len();
        let got = run_tail(&c, &tail, &trunk_maps(&c, &tail));
        for image in got.chunks(got.len() / BATCH) {
            assert!(image.len() > classes, "{name}: the logits are padded");
            assert!(
                image[classes..].iter().all(|v| v.to_bits() == 0),
                "{name}: {image:?}"
            );
        }
    }
}

/// An engine's graph cannot carry the minus infinity of the program's padding bias: it pads the
/// logits with the lowest finite FP16 value, and the softmax makes the same probabilities of them.
#[test]
fn a_classifier_tail_gives_the_finite_padding_of_an_engine_no_probability() {
    for name in CLASSIFIERS {
        let c = case(name);
        let tail = lower_tail(&c.program).expect(name);
        let classes = task_model(name).1.class_names.len();
        let width = tail.program.buffers[tail.maps[0].0 as usize].c;
        // logits of at most zero, so a padding value that is merely small would still show
        let logits = |padding: f32| -> Vec<f32> {
            (0..BATCH)
                .flat_map(|image| {
                    (0..width).map(move |i| {
                        if i < classes {
                            ((i + image) % 3) as f32 * 0.25 - 0.5
                        } else {
                            padding
                        }
                    })
                })
                .collect()
        };
        let infinite = run_tail(&c, &tail, &[logits(f32::NEG_INFINITY)]);
        let finite = run_tail(&c, &tail, &[logits(-65504.0)]);
        assert_eq!(finite.len(), infinite.len(), "{name}");
        for (i, (f, n)) in finite.iter().zip(&infinite).enumerate() {
            assert_eq!(f.to_bits(), n.to_bits(), "{name}: value {i}");
        }
        for image in finite.chunks(width) {
            assert!(
                image[classes..].iter().all(|v| v.to_bits() == 0),
                "{name}: {image:?}"
            );
        }
    }
}

#[test]
fn a_program_with_no_head_step_is_refused() {
    let mut c = case("tiny_detect");
    let tail = lower_tail(&c.program).expect("cuts");
    c.program.steps.truncate(tail.cut);
    assert_eq!(lower_tail(&c.program), Err(TailError::NoTail));
}

#[test]
fn network_compute_after_the_first_head_step_is_refused() {
    let mut c = case("tiny_detect");
    let first = c.program.steps[0];
    c.program.steps.push(first);
    assert!(matches!(
        lower_tail(&c.program),
        Err(TailError::NetworkAfterCut { .. })
    ));
}

#[test]
fn a_fixture_exists_for_every_name() {
    for name in MODELS {
        assert!(task_dir(name).join("model.json").exists(), "{name}");
    }
}
