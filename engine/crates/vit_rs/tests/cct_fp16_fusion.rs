//! Plan 12 K2 (b): in the FP16 lowering of the plate reader every dynamic tanh (two pointwise
//! depthwise convolutions, `sigmoid(2 alpha x)` then `2 gamma s + (beta - gamma)`) is one launch: two
//! norms in each block over the patches and over the slots, and the reducer's. The program, which is the
//! FP32 reference's and the host FP16 runner's, keeps its two steps; the byte comparison on a card is
//! owed to the wave.

use gpu_nn::net::cuda::{Op, launches_fp16};
use gpu_nn::net::fp16::Fp16Program;
use gpu_nn::net::session::arena_fp16;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_nn::net::{ConvKind, Step};
use vit_rs::cct::{CctSpec, Stop, lower};

/// A reader of the real one's shape rules at a small size: the widths are whole 16-byte rows, which the
/// tiny fixture's are not (its stem has 4 and 6 channels), so it has no FP16 form.
fn small_reader() -> CctSpec {
    serde_json::from_value(serde_json::json!({
        "family": "cct",
        "input_channels": 3,
        "input_height": 16,
        "input_width": 32,
        "stem_channels": [8, 8, 16, 16],
        "patch": 2,
        "grid_height": 4,
        "grid_width": 8,
        "tokens": 32,
        "width": 32,
        "heads": 2,
        "mlp_ratio": 1.0,
        "layers": 2,
        "post_layers": 1,
        "reducer_heads": 4,
        "slots": 4,
        "classes": 8,
        "pad_char": "_"
    }))
    .expect("the attributes")
}

#[test]
fn every_dynamic_tanh_of_the_reader_is_one_launch() {
    let spec = small_reader();
    let lowered = lower(&spec, Stop::Logits).expect("lowers");
    let fp = Fp16Program::new(&lowered.program).expect("an FP16 form");
    let norms = 2 * (spec.layers + spec.post_layers) + 1;
    let depthwise = fp
        .program
        .steps
        .iter()
        .filter(|s| matches!(s, Step::Conv(c) if c.kind == ConvKind::Depthwise))
        .count();
    assert_eq!(
        depthwise,
        2 * norms,
        "two convolutions per norm in the program"
    );
    for batch in [1, 8] {
        let arena = arena_fp16(&fp, batch).expect("a plan");
        let plan = launches_fp16(&fp, &arena, batch, &Tiles(&TuneTable::new())).expect("lowers");
        let pairs = plan
            .ops
            .iter()
            .filter(|o| matches!(o, Op::DwPair16(_)))
            .count();
        let separate = plan.ops.iter().filter(|o| matches!(o, Op::Dw16(_))).count();
        assert_eq!(pairs, norms, "fused norms at batch {batch}");
        assert_eq!(separate, 0, "depthwise launches left at batch {batch}");
    }
}
