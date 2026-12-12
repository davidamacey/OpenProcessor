//! The transpose step on a real device (lane `v8-k4-transpose`): the shapes of the blendshape
//! model, `[2, 96]` and `[97, 64]` each way, at batch 1, 2 and 16, byte for byte against a plain
//! loop (a transpose moves values, so nothing is rounded), in FP32 and through the FP16 form.
//!
//! Pending wave run, as `main.rs` says: needs `--features kernels` with the `elementwise`, `gelu`,
//! `attn` and `clip` areas built (and `convmma` for the FP16 leg, a card of compute capability 8.0 or
//! newer) and `CUDAKIT_REQUIRE_GPU=1`.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- transpose`

use cudakit::cudarc::driver::CudaSlice;
use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::{Bound, Runner, TileChoice, launches_fp16};
use gpu_nn::net::fp16::{Format, Fp16Program};
use gpu_nn::net::{Conv, Program};
use gpu_nn::shape::AttnShape;
use half::f16;

use crate::device::open;
use crate::transpose_programs::{
    BATCHES, SHAPES, arena_of, arena_of16, bits, expected, expected16, ids, program, program16,
};

struct Fixed;

impl TileChoice for Fixed {
    fn conv(&self, _: &Conv, _: usize) -> Tile {
        Tile::T64x64W8
    }

    fn attention(&self, _: &AttnShape) -> (Tile, Tile) {
        (Tile::T64x32, Tile::T32x32)
    }
}

/// The weights as the device reads them: FP32 words, or FP16 where the form says so.
fn upload(
    runner: &Runner,
    program: &Program,
    weights: &[Vec<f32>],
    formats: Option<&[Format]>,
) -> Vec<CudaSlice<u8>> {
    assert_eq!(program.weights.len(), weights.len());
    weights
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let half = formats.is_some_and(|f| f[i] == Format::F16);
            let bytes: Vec<u8> = if half {
                w.iter()
                    .flat_map(|v| f16::from_f32(*v).to_le_bytes())
                    .collect()
            } else {
                w.iter().flat_map(|v| v.to_le_bytes()).collect()
            };
            runner.stream().clone_htod(&bytes).expect("a weight")
        })
        .collect()
}

#[test]
fn the_device_transposes_every_shape_of_the_blendshape_model_byte_for_byte()
-> Result<(), cudakit::Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let runner = Runner::load(&runtime)
        .and_then(Runner::with_transformer)
        .and_then(Runner::with_clip)
        .expect("the areas are built");
    for (rows, c) in SHAPES {
        let (p, weights) = program(rows, c);
        for batch in BATCHES {
            let arena = arena_of(&p, batch);
            let device_arena = runner.alloc_arena(arena.total_bytes).expect("an arena");
            let mut bound = Bound::new(&runner, &p, &arena, batch, &device_arena).expect("bound");
            let ids = ids(batch, rows);
            let mut staged = runner.alloc_input(ids.len() * 4).expect("an input buffer");
            bound
                .upload_ids(&runner, &ids, &mut staged)
                .expect("the ids");
            let uploaded = upload(&runner, &p, &weights, None);
            let refs: Vec<&CudaSlice<u8>> = uploaded.iter().collect();
            bound.run(&runner, &staged, &refs).expect("a run");
            let got = bound.read_output(&runner).expect("the output");
            assert_eq!(
                bits(&got),
                bits(&expected(rows, c, batch, &ids)),
                "[{rows}, {c}] at batch {batch}"
            );
        }
    }
    Ok(())
}

#[test]
fn the_fp16_form_transposes_every_shape_of_the_blendshape_model_byte_for_byte()
-> Result<(), cudakit::Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let runner = Runner::load(&runtime)
        .and_then(Runner::with_transformer)
        .and_then(Runner::with_convmma)
        .expect("the areas are built");
    for (rows, c) in SHAPES {
        let (p, weights) = program16(rows, c);
        let fp = Fp16Program::new(&p).expect("an FP16 form");
        for batch in BATCHES {
            let arena = arena_of16(&fp, batch);
            let plan = launches_fp16(&fp, &arena, batch, &Fixed).expect("lowers");
            let device_arena = runner.alloc_arena(arena.total_bytes).expect("an arena");
            let mut bound = Bound::from_plan(&runner, plan, &device_arena).expect("bound");
            let staged = runner.alloc_input(1).expect("an input buffer");
            let uploaded = upload(&runner, &p, &weights, Some(&fp.weight_formats));
            let refs: Vec<&CudaSlice<u8>> = uploaded.iter().collect();
            bound.run(&runner, &staged, &refs).expect("a run");
            let got = bound.read_output(&runner).expect("the output");
            // The table's values are exact in FP16, so the casts and the transpose lose nothing.
            assert_eq!(
                bits(&got),
                bits(&expected16(rows, c, batch)),
                "[{rows}, {c}] at batch {batch}"
            );
        }
    }
    Ok(())
}
