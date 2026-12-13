//! The values step on a real device: the blendshape model's input shape and a second, at batch 1,
//! 2 and 16, byte for byte (a copy and an identity convolution lose nothing), FP32 and through the
//! FP16 form.
//!
//! Pending wave run, as `main.rs` says: `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels
//! --test gpu -- values`, with the `convmma` area built (compute capability 8.0 or newer) for the FP16 leg.

use cudakit::cudarc::driver::CudaSlice;
use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::{Bound, Runner, TileChoice, launches_fp16};
use gpu_nn::net::fp16::{Format, Fp16Program};
use gpu_nn::net::{Conv, Program};
use gpu_nn::shape::AttnShape;
use half::f16;

use crate::device::open;
use crate::values_programs::{BATCHES, SHAPES, arena_of, arena_of16, bits, bytes, program, values};

struct Fixed;

impl TileChoice for Fixed {
    fn conv(&self, _: &Conv, _: usize) -> Tile {
        Tile::T64x64W8
    }

    fn attention(&self, _: &AttnShape) -> (Tile, Tile) {
        (Tile::T64x32, Tile::T32x32)
    }
}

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
            let raw: Vec<u8> = if half {
                w.iter()
                    .flat_map(|v| f16::from_f32(*v).to_le_bytes())
                    .collect()
            } else {
                bytes(w)
            };
            runner.stream().clone_htod(&raw).expect("a weight")
        })
        .collect()
}

#[test]
fn the_device_loads_the_values_of_every_image_byte_for_byte() -> Result<(), cudakit::Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let runner = Runner::load(&runtime).expect("the areas are built");
    for (rows, c) in SHAPES {
        let (p, weights) = program(rows, c);
        for batch in BATCHES {
            let arena = arena_of(&p, batch);
            let device_arena = runner.alloc_arena(arena.total_bytes).expect("an arena");
            let mut bound = Bound::new(&runner, &p, &arena, batch, &device_arena).expect("bound");
            let input = values(batch, rows, c);
            let raw = bytes(&input);
            let mut staged = runner.alloc_input(raw.len()).expect("an input buffer");
            runner.upload_input(&raw, &mut staged).expect("the values");
            let uploaded = upload(&runner, &p, &weights, None);
            let refs: Vec<&CudaSlice<u8>> = uploaded.iter().collect();
            bound.run(&runner, &staged, &refs).expect("a run");
            let got = bound.read_output(&runner).expect("the output");
            assert_eq!(bits(&got), bits(&input), "[{rows}, {c}] at batch {batch}");
        }
    }
    Ok(())
}

#[test]
fn the_fp16_form_loads_the_values_and_casts_them_for_the_convolution() -> Result<(), cudakit::Error>
{
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let runner = Runner::load(&runtime)
        .and_then(Runner::with_convmma)
        .expect("the areas are built");
    for (rows, c) in SHAPES {
        let (p, weights) = program(rows, c);
        let fp = Fp16Program::new(&p).expect("an FP16 form");
        for batch in BATCHES {
            let arena = arena_of16(&fp, batch);
            let plan = launches_fp16(&fp, &arena, batch, &Fixed).expect("lowers");
            let device_arena = runner.alloc_arena(arena.total_bytes).expect("an arena");
            let mut bound = Bound::from_plan(&runner, plan, &device_arena).expect("bound");
            let input = values(batch, rows, c);
            let raw = bytes(&input);
            let mut staged = runner.alloc_input(raw.len()).expect("an input buffer");
            runner.upload_input(&raw, &mut staged).expect("the values");
            let uploaded = upload(&runner, &p, &weights, Some(&fp.weight_formats));
            let refs: Vec<&CudaSlice<u8>> = uploaded.iter().collect();
            bound.run(&runner, &staged, &refs).expect("a run");
            let got = bound.read_output(&runner).expect("the output");
            assert_eq!(bits(&got), bits(&input), "[{rows}, {c}] at batch {batch}");
        }
    }
    Ok(())
}
