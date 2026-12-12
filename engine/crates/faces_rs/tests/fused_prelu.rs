//! Plan 12 K2 (a): in the FP16 lowering of the real IResNet-50 recogniser every block's first
//! convolution and the `PReLU` after it are one tensor-core launch (the slope is read in the
//! epilogue); only the stem's `PReLU` keeps its own launch. The unfused program, which is the FP16
//! host runner's and the reference of the byte test owed to the wave, is unchanged: the fusion is the
//! lowering's.

use faces_rs::arcface::{self, ArcfaceSpec};
use gpu_nn::net::cuda::{Op, launches_fp16};
use gpu_nn::net::fp16::Fp16Program;
use gpu_nn::net::session::arena_fp16;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_nn::net::{ConvKind, Step};

fn r50() -> ArcfaceSpec {
    serde_json::from_value(serde_json::json!({
        "family": "iresnet",
        "input_size": [112, 112],
        "stem": 64,
        "stages": [
            {"blocks": 3, "planes": 64, "stride": 2},
            {"blocks": 4, "planes": 128, "stride": 2},
            {"blocks": 14, "planes": 256, "stride": 2},
            {"blocks": 3, "planes": 512, "stride": 2}
        ],
        "embedding": 512,
        "final_map": [7, 7],
        "normalize": {"mean": 127.5, "std": 127.5, "folded_into": "stem.weight", "scale": 2.0}
    }))
    .expect("the IResNet-50 attributes")
}

#[test]
fn every_block_prelu_is_fused_into_its_convolution_and_the_stems_is_not() {
    let lowered = arcface::lower(&r50(), (112, 112)).expect("lowers");
    let fp = Fp16Program::new(&lowered.program).expect("an FP16 form");
    let steps = &fp.program.steps;
    let prelus = steps.iter().filter(|s| matches!(s, Step::Prelu(_))).count();
    let blocks = 3 + 4 + 14 + 3;
    assert_eq!(
        prelus,
        blocks + 1,
        "a PReLU per block and one after the stem"
    );
    for batch in [1, 8, 32] {
        let arena = arena_fp16(&fp, batch).expect("a plan");
        let plan = launches_fp16(&fp, &arena, batch, &Tiles(&TuneTable::new())).expect("lowers");
        let fused = plan
            .ops
            .iter()
            .filter(|o| matches!(o, Op::ConvMma(c) if c.slope.is_some()))
            .count();
        let separate = plan
            .ops
            .iter()
            .filter(|o| matches!(o, Op::Prelu16(_)))
            .count();
        assert_eq!(fused, blocks, "fused convolutions at batch {batch}");
        assert_eq!(separate, 1, "the stem's PReLU at batch {batch}");
        let convs = steps
            .iter()
            .filter(|s| matches!(s, Step::Conv(c) if c.kind == ConvKind::Dense))
            .count();
        let launched = plan
            .ops
            .iter()
            .filter(|o| matches!(o, Op::ConvMma(_)))
            .count();
        assert_eq!(launched, convs, "no convolution is dropped or added");
        assert_eq!(
            plan.ops.len(),
            steps.len() - blocks + fp.casts.len(),
            "one launch fewer per fused pair"
        );
    }
}
