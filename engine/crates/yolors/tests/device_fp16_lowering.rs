//! The device lowering of the real tiny YOLO26 model in FP16, on any machine (card P2.3, slice 3):
//! the FP16 plan is smaller than the FP32 one, every span lies inside it at two bytes per element,
//! every op carries the geometry and the tile of the step the host FP16 runner runs, the weights
//! the plan names as FP16 are the ones `weights::fp16` converts, and a weight FP16 cannot hold is
//! refused by its tensor name.

mod common;

use common::tiny_w8;
use gpu_nn::net::cuda::{LaunchPlan, Op, Spans, launches_fp16};
use gpu_nn::net::fp16::{Format, Fp16Program};
use gpu_nn::net::host::Arena;
use gpu_nn::net::{ConvKind, Step};
use gpu_nn::shape::ConvShape;
use yolors::arch::{WeightPlan, lower};
use yolors::plan::tune::{ConvKey, Tiles, TuneTable};
use yolors::plan::{self, Precision};
use yolors::weights::fp16::{HalfError, Stored, for_program};
use yolors::weights::{self};

struct Model {
    fp: Fp16Program,
    weights: Vec<WeightPlan>,
    host: Vec<Vec<f32>>,
    fp32_arena: u64,
}

fn model() -> Model {
    let (manifest, spec) = tiny_w8();
    let lowered = lower(&spec, (64, 64)).expect("the model lowers");
    let host = weights::load(&common::tiny_w8_dir(), &manifest, &lowered.weights).expect("weights");
    let fp32_arena = plan::arena(&lowered.program, 2, Precision::Fp32)
        .expect("a plan")
        .total_bytes;
    Model {
        fp: Fp16Program::new(&lowered.program).expect("an FP16 form"),
        weights: lowered.weights,
        host,
        fp32_arena,
    }
}

fn fits(spans: &Spans, element: u64, arena: &Arena) {
    for s in spans.as_slice() {
        assert_eq!(s.byte % element, 0, "{s:?} misaligned");
        assert!(
            s.byte + s.len as u64 * element <= arena.total_bytes,
            "{s:?} outside the {} byte arena",
            arena.total_bytes
        );
    }
}

/// `(step index, step, op)` of every step of the rewritten program, the casts skipped.
fn per_step<'a>(m: &'a Model, plan: &'a LaunchPlan) -> Vec<(usize, &'a Step, &'a Op)> {
    let mut at = 0;
    let mut out = Vec::new();
    for (index, step) in m.fp.program.steps.iter().enumerate() {
        at += m.fp.casts_at(index).count();
        out.push((index, step, &plan.ops[at]));
        at += 1;
    }
    assert_eq!(
        at + m.fp.casts_at(m.fp.program.steps.len()).count(),
        plan.ops.len()
    );
    out
}

#[test]
fn the_fp16_plan_is_smaller_and_every_span_fits_it_at_two_bytes_per_element() {
    let m = model();
    let tiles = TuneTable::new();
    for batch in [1, 2] {
        let arena = plan::arena_fp16(&m.fp, batch).expect("a plan");
        let launch = launches_fp16(&m.fp, &arena, batch, &Tiles(&tiles)).expect("lowers");
        assert!(launch.arena_bytes <= arena.total_bytes);
        let p = &launch.pools;
        fits(&p.u16_read, 2, &arena);
        fits(&p.u16_write, 2, &arena);
        fits(&p.f32_read, 4, &arena);
        fits(&p.f32_write, 4, &arena);
        fits(&p.u32_read, 4, &arena);
        fits(&p.u32_write, 4, &arena);
        fits(&p.u64_write, 8, &arena);
        assert!(
            !p.u16_read.as_slice().is_empty() && !p.u16_write.as_slice().is_empty(),
            "the tensor-core steps read and write FP16"
        );
    }
    let two = plan::arena_fp16(&m.fp, 2).expect("a plan").total_bytes;
    assert!(two < m.fp32_arena, "{two} against {}", m.fp32_arena);
}

#[test]
fn every_convolution_op_has_the_geometry_and_tile_of_its_step() {
    let m = model();
    let tiles = TuneTable::new();
    let arena = plan::arena_fp16(&m.fp, 2).expect("a plan");
    let launch = launches_fp16(&m.fp, &arena, 2, &Tiles(&tiles)).expect("lowers");
    let (mut dense, mut depthwise) = (0, 0);
    for (_, step, op) in per_step(&m, &launch) {
        let Step::Conv(c) = step else { continue };
        let want = ConvShape {
            batch: 2,
            h: c.in_hw.0,
            w: c.in_hw.1,
            c_in: c.src.c,
            c_out: c.dst.c,
            k: c.k,
            stride: c.stride,
            pad: c.pad,
        };
        match (c.kind, op) {
            (ConvKind::Dense, Op::ConvMma(o)) => {
                dense += 1;
                assert_eq!(o.shape, want);
                assert_eq!(
                    (o.weight, o.bias, o.wc, o.act),
                    (c.weight, c.bias, c.wc, c.act)
                );
                assert_eq!(o.residual.is_some(), c.residual.is_some());
                let key = ConvKey::of(c).expect("a dense key");
                assert_eq!(o.tile, tiles.tile(&key));
            }
            (ConvKind::Depthwise, Op::Dw16(o)) => {
                depthwise += 1;
                assert_eq!(o.shape, want);
            }
            (kind, other) => panic!("{kind:?} lowered to {other:?}"),
        }
    }
    assert!(dense > 10, "{dense}");
    let _ = depthwise;
}

#[test]
fn the_planned_weight_bytes_are_the_converted_tensors_bytes() {
    let m = model();
    let stored = for_program(&m.fp, &m.weights, m.host.clone()).expect("converts");
    let arena = plan::arena_fp16(&m.fp, 1).expect("a plan");
    let launch = launches_fp16(&m.fp, &arena, 1, &Tiles(&TuneTable::new())).expect("lowers");
    let bytes: Vec<usize> = stored.iter().map(Stored::bytes).collect();
    assert_eq!(launch.weight_bytes, bytes);
    assert_eq!(launch.weight_formats, m.fp.weight_formats);
    assert!(launch.weight_formats.contains(&Format::F16));
    assert!(launch.flags, "the island's casts flag overflow");
}

#[test]
fn a_weight_fp16_cannot_hold_is_refused_by_its_tensor_name() {
    let m = model();
    let at =
        m.fp.weight_formats
            .iter()
            .position(|f| *f == Format::F16)
            .expect("a dense weight");
    let mut host = m.host.clone();
    host[at][3] = 1.0e6;
    match for_program(&m.fp, &m.weights, host) {
        Err(HalfError::OutOfRange { name, index, .. }) => {
            assert_eq!(name, m.weights[at].name);
            assert_eq!(index, 3);
        }
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}

#[test]
fn a_weight_the_program_reads_in_the_other_format_is_refused_by_its_tensor_name() {
    let mut m = model();
    let bias =
        m.fp.weight_formats
            .iter()
            .position(|f| *f == Format::F32)
            .expect("a bias");
    m.fp.weight_formats[bias] = Format::F16;
    match for_program(&m.fp, &m.weights, m.host.clone()) {
        Err(HalfError::Format { name, want }) => {
            assert_eq!(name, m.weights[bias].name);
            assert_eq!(want, Format::F16);
        }
        other => panic!("expected a format refusal, got {other:?}"),
    }
    m.fp.weight_formats.pop();
    assert!(matches!(
        for_program(&m.fp, &m.weights, m.host.clone()),
        Err(HalfError::Count(..))
    ));
}

#[test]
fn buffers_alive_at_the_same_step_never_share_bytes_in_the_fp16_plan() {
    let m = model();
    for batch in [1, 2, 3] {
        let arena = plan::arena_fp16(&m.fp, batch).expect("a plan");
        let lives = m.fp.lifetimes();
        let size = |i: usize| m.fp.buffer_bytes(gpu_nn::net::BufferId(i as u32), batch);
        let mut checked = 0;
        for a in 0..lives.len() {
            for b in a + 1..lives.len() {
                let (Some((a0, a1)), Some((b0, b1))) = (lives[a], lives[b]) else {
                    continue;
                };
                if a0 > b1 || b0 > a1 || size(a) == 0 || size(b) == 0 {
                    continue;
                }
                let (x, y) = (
                    arena.offsets[a]..arena.offsets[a] + size(a),
                    arena.offsets[b]..arena.offsets[b] + size(b),
                );
                assert!(
                    x.end <= y.start || y.end <= x.start,
                    "buffers {a} and {b} are alive together and overlap: {x:?} {y:?}"
                );
                checked += 1;
            }
        }
        assert!(checked > 20);
    }
}
