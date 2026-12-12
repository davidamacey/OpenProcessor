//! The square buckets are unchanged by the rectangular ones: the lowered program and the plan of
//! its weights at each square bucket of the tiny model hash to the values recorded before shapes
//! became `(height, width)` (FNV-1a of the `Debug` text of `Lowered::program` and
//! `Lowered::weights`, at `Stop::Embedding`).

mod common;

use common::tiny;
use vit_rs::arch::{Stop, lower};

fn fnv1a(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn the_square_buckets_lower_to_the_programs_recorded_before_rectangles() {
    let (_, spec, _) = tiny();
    for (side, program, weights) in [
        (32, 0xfabb_d25f_37a6_9665_u64, 0xdc8f_4b37_9d7a_b363_u64),
        (24, 0xa1d3_ab4e_e297_91f7, 0x2b5a_bb8c_46e0_8d01),
    ] {
        let lowered = lower(&spec, (side, side), Stop::Embedding).expect("lowers");
        assert_eq!(
            fnv1a(&format!("{:?}", lowered.program)),
            program,
            "{side} px program"
        );
        assert_eq!(
            fnv1a(&format!("{:?}", lowered.weights)),
            weights,
            "{side} px weights"
        );
    }
}
