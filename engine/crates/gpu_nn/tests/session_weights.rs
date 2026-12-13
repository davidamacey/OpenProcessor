//! What an FP16 session holds on the card, proved on `gpu_runtime`'s fake card (no GPU): the FP16
//! weights and the FP32 weights of its head island only, never an FP32 copy of an FP16 tensor, and
//! an arena planned for FP16 alone, with no room kept for an FP32 pass (owner decision of 12 Dec:
//! one precision per loaded model).

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::net::cuda::{resident_weights, session_arena_bytes};
use gpu_nn::net::fp16::{Format, Fp16Program};
use gpu_nn::net::heads::Softmax;
use gpu_nn::net::session::arena_fp16;
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, FirstConv, Pool, Program, ProgramInput, Step, View,
    WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;
use gpu_runtime::fake::{FakeDevice, FakeProbe};
use gpu_runtime::{EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget, WeightStore};

const BUDGET: u64 = 64 << 20;

fn view(buf: u32, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off: 0,
        c,
        row_off: 0,
    }
}

fn conv(src: View, dst: View, w: u32) -> Step {
    Step::Conv(Conv {
        kind: ConvKind::Dense,
        src,
        dst,
        residual: None,
        weight: WeightId(w),
        bias: WeightId(w + 1),
        wc: src.c.next_multiple_of(8),
        k: 1,
        stride: 1,
        pad: 0,
        act: Activation::Silu,
        in_hw: (8, 8),
    })
}

/// First layer 3 -> 8, dense 8 -> 16, 5x5 pool, dense 16 -> 8, then an FP32 island (a softmax), on
/// 8 x 8 images: the toy chain of the device session's tests.
fn chain() -> Program {
    let buf = |c| BufferDesc { rows: 64, c };
    Program {
        buffers: vec![buf(8), buf(16), buf(16), buf(8), buf(8)],
        weights: [64, 8, 128, 16, 128, 8]
            .map(|len| WeightDesc { len })
            .to_vec(),
        steps: vec![
            Step::First(FirstConv {
                dst: view(0, 8),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::Silu,
                centred: false,
                in_hw: (8, 8),
            }),
            conv(view(0, 8), view(1, 16), 2),
            Step::MaxPool5(Pool {
                src: view(1, 16),
                dst: view(2, 16),
                in_hw: (8, 8),
            }),
            conv(view(2, 16), view(3, 8), 4),
            Step::Softmax(Softmax {
                src: view(3, 8),
                dst: view(4, 8),
                rows: 64,
            }),
        ],
        input: ProgramInput::Planes { hw: (8, 8) },
        output: BufferId(4),
    }
}

/// Distinct values per tensor, so no two tensors share a digest.
fn weights(program: &Program) -> Vec<Vec<f32>> {
    program
        .weights
        .iter()
        .enumerate()
        .map(|(i, w)| {
            (0..w.len)
                .map(|j| 0.001 * (i * 1000 + j) as f32 + 0.5)
                .collect()
        })
        .collect()
}

fn store() -> (Arc<FakeDevice>, WeightStore<FakeDevice>) {
    let dev = Arc::new(FakeDevice::new(BUDGET, BUDGET));
    let gov = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: BUDGET,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            Arc::new(FakeProbe::new(BUDGET, BUDGET)),
        )
        .expect("a governor"),
    );
    let staging = Arc::new(PinnedPool::new(Arc::clone(&dev), 1 << 16, 2).expect("staging"));
    let store = WeightStore::new(
        Arc::clone(&dev),
        gov,
        staging,
        Arc::new(NoSink),
        Duration::from_secs(2),
    );
    (dev, store)
}

#[test]
fn an_fp16_session_holds_its_fp16_weights_and_its_island_and_no_fp32_copy() {
    let program = chain();
    let fp = Fp16Program::new(&program).expect("an FP16 form");
    let labels: Vec<String> = (0..program.weights.len())
        .map(|i| format!("w{i}"))
        .collect();
    let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
    let host = weights(&program);
    // What the program reads: 2 bytes per element of an FP16 tensor, 4 of an FP32 one.
    let served: u64 = program
        .weights
        .iter()
        .zip(&fp.weight_formats)
        .map(|(w, f)| w.len as u64 * f.bytes())
        .sum();
    let fp32_copy: u64 = program.weights.iter().map(|w| w.len as u64 * 4).sum();
    assert!(
        fp.weight_formats.contains(&Format::F16),
        "the premise: the chain has FP16 tensors"
    );

    let (dev, store) = store();
    let resident = resident_weights(
        &store,
        &ModelId::new("chain16"),
        Some(&fp),
        &labels,
        host.clone(),
    )
    .expect("the weights");
    assert_eq!(resident.len(), program.weights.len());
    assert_eq!(
        store.resident_bytes(),
        served,
        "an FP16 session holds what it reads, not an FP32 copy beside it ({fp32_copy} bytes)"
    );
    assert_eq!(dev.live_bytes(), served, "and the card holds no more");
    for (tensor, format) in resident.iter().zip(&fp.weight_formats) {
        let dtype = match format {
            Format::F16 => gpu_runtime::Dtype::F16,
            Format::F32 => gpu_runtime::Dtype::F32,
        };
        assert_eq!(tensor.dtype(), dtype);
    }
    drop(resident);
    assert_eq!(store.resident_bytes(), 0, "freed with the session");

    // An FP32 session holds the FP32 tensors, once.
    let resident = resident_weights(&store, &ModelId::new("chain32"), None, &labels, host)
        .expect("the FP32 weights");
    assert_eq!(store.resident_bytes(), fp32_copy);
    drop(resident);
}

#[test]
fn an_fp16_arena_is_its_largest_fp16_plan_with_no_room_for_an_fp32_image() {
    let program = chain();
    let fp = Fp16Program::new(&program).expect("an FP16 form");
    for max_batch in [1, 3] {
        let largest = (1..=max_batch)
            .map(|b| arena_fp16(&fp, b).expect("a plan").total_bytes)
            .max()
            .expect("a size");
        let fp16 = session_arena_bytes(&program, true, max_batch).expect("the FP16 arena");
        let fp32 = session_arena_bytes(&program, false, max_batch).expect("the FP32 arena");
        assert_eq!(fp16, largest, "batch {max_batch}: the FP16 plans alone");
        assert!(fp16 < fp32, "batch {max_batch}: {fp16} against {fp32}");
    }
}
