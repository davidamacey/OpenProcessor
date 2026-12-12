//! The FP16 lowering of the real-shaped plate reader (width 112, two heads of 56, a reducer of four
//! heads of 28), on any machine: every attention lands on the tensor-core kernels of the `vit16`
//! area, the blocks' on the 64-wide one and the reducer's on the 32-wide one. A head of 56 or 28 is
//! no head those kernels take, so the lowering pads each head with zero channels
//! ([`vit_rs::cct::spec::attention_head_dim`]); this test is what keeps the attention off the scalar
//! kernel.

use gpu_nn::kernels::NnKernels;
use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::{Op, TileChoice, launches_fp16};
use gpu_nn::net::fp16::Fp16Program;
use gpu_nn::net::host::Arena;
use gpu_nn::net::{BufferId, Conv};
use gpu_nn::shape::AttnShape;
use vit_rs::cct::{CctSpec, Stop, lower};

/// The shape of the reader the product installs (`model.json` `spec`): 64 x 128 crops, 512 tokens,
/// five blocks, a ten-slot reducer and three blocks over the slots.
fn real_shaped() -> CctSpec {
    CctSpec {
        family: "cct".to_owned(),
        input_channels: 3,
        input_height: 64,
        input_width: 128,
        stem_channels: vec![48, 80, 96, 112],
        patch: 2,
        grid_height: 16,
        grid_width: 32,
        tokens: 512,
        width: 112,
        heads: 2,
        mlp_ratio: 1.0,
        layers: 5,
        post_layers: 3,
        reducer_heads: 4,
        slots: 10,
        classes: 37,
        pad_char: "_".to_owned(),
    }
}

struct Fixed;

impl TileChoice for Fixed {
    fn conv(&self, _: &Conv, _: usize) -> Tile {
        Tile::T64x64W8
    }

    fn attention(&self, _: &AttnShape) -> (Tile, Tile) {
        (Tile::T64x32, Tile::T32x32)
    }
}

/// An arena with every buffer on its own bytes, 256 aligned, at the program's FP16 sizes.
fn arena_of(fp: &Fp16Program, batch: usize) -> Arena {
    let mut at = 0u64;
    let offsets = (0..fp.program.buffers.len())
        .map(|i| {
            let here = at;
            at += fp
                .buffer_bytes(BufferId(u32::try_from(i).expect("few")), batch)
                .next_multiple_of(256);
            here
        })
        .collect();
    Arena {
        offsets,
        total_bytes: at,
    }
}

#[test]
fn every_attention_of_the_reader_lowers_to_the_tensor_core_kernels() {
    let spec = real_shaped();
    let lowered = lower(&spec, Stop::Logits).expect("a lowering");
    let fp = Fp16Program::new(&lowered.program).expect("an FP16 form");
    assert!(fp.needs_vit16(), "the program says it needs the vit16 area");
    for batch in [1, 8, 32] {
        let plan = launches_fp16(&fp, &arena_of(&fp, batch), batch, &Fixed).expect("lowers");
        let entries: Vec<_> = plan
            .ops
            .iter()
            .filter(|op| matches!(op, Op::Sdpa16(_) | Op::SdpaFlash16(_)))
            .map(|op| (matches!(op, Op::SdpaFlash16(_)), op.entries().to_vec()))
            .collect();
        let blocks = spec.layers + spec.post_layers;
        assert_eq!(entries.len(), blocks + 1, "batch {batch}");
        // The blocks run in the order of the program: the first five over the tokens, then the
        // reducer, then the three over the slots.
        for (i, (flash, entry)) in entries.iter().enumerate() {
            let want = if i == spec.layers {
                "vit16_attn_h32_f16"
            } else {
                "vit16_attn_h64_f16"
            };
            assert!(
                flash,
                "attention {i} at batch {batch} is on the scalar kernel"
            );
            assert_eq!(entry, &[(NnKernels::Vit16, want)], "attention {i}");
        }
    }
}
