//! The device runner on a real device: a program with a concatenation, an offset view, a pool, an
//! upsample and a residual run by `Runner` and `Bound` on the arena offsets of a plan, against the
//! host runner on the same program, plan and weights, and a transformer block (every vit step,
//! the products on cuBLASLt) the same way.
//!
//! Pending wave run: needs `--features kernels`, the `conv`, `yolo`, `norm`, `gelu` and `attn` areas
//! built in the pinned builder image (`engine/kernels/manifest.toml`) and `CUDAKIT_REQUIRE_GPU=1`; without the switch
//! the test returns at once.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- net_cuda`

use cudakit::cudarc::driver::CudaSlice;
use gpu_nn::net::cuda::{Bound, Runner};
use gpu_nn::net::host;

use crate::device::open;

use crate::net_programs::{BATCH, concat, faces, maxblur, transformer};

#[test]
fn the_device_runner_matches_the_host_runner_on_a_concatenation() -> Result<(), cudakit::Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let (program, weights, arena) = concat();
    let input: Vec<u8> = (0..BATCH * 3 * 16).map(|i| (i * 37 % 251) as u8).collect();
    let want = host::run(&program, &weights, &arena, BATCH, &input).expect("the host run");
    let runtime = std::sync::Arc::new(runtime);
    let runner = Runner::load(&runtime).expect("the areas are built");
    let device_arena = runner.alloc_arena(arena.total_bytes).expect("an arena");
    let mut bound = Bound::new(&runner, &program, &arena, BATCH, &device_arena).expect("bound");
    let mut staged = runner.alloc_input(input.len()).expect("an input buffer");
    runner.upload_input(&input, &mut staged).expect("upload");
    let stream = runner.stream();
    let uploaded: Vec<CudaSlice<u8>> = weights
        .iter()
        .map(|w| {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            stream.clone_htod(&bytes).expect("a weight")
        })
        .collect();
    let refs: Vec<&CudaSlice<u8>> = uploaded.iter().collect();
    bound.run(&runner, &staged, &refs).expect("a run");
    let got = bound.read_output(&runner).expect("the output");
    assert_eq!(got.len(), want.len());
    // A convolution's sum order differs between the kernel and the host emulation; the figure of
    // `conv_nhwc_f32` in tolerances.toml bounds it, a mis-addressed view would be off by far more.
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs() / (1.0 + w.abs()))
        .fold(0.0_f32, f32::max);
    assert!(worst < 1e-4, "worst relative difference {worst}");
    // The same run again gives the same bits: the aliases hold no state.
    bound.run(&runner, &staged, &refs).expect("a second run");
    assert_eq!(bound.read_output(&runner).expect("output"), got);
    Ok(())
}

#[test]
fn the_device_runner_matches_the_host_runner_on_a_transformer_block() -> Result<(), cudakit::Error>
{
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let (program, weights, arena) = transformer();
    let want = host::run(&program, &weights, &arena, BATCH, &[]).expect("the host run");
    let runtime = std::sync::Arc::new(runtime);
    let runner = Runner::load(&runtime)
        .and_then(Runner::with_transformer)
        .expect("the areas are built and cuBLASLt loads");
    let device_arena = runner.alloc_arena(arena.total_bytes).expect("an arena");
    let mut bound = Bound::new(&runner, &program, &arena, BATCH, &device_arena).expect("bound");
    // The program reads no input planes.
    let staged = runner.alloc_input(1).expect("an input buffer");
    let stream = runner.stream();
    let uploaded: Vec<CudaSlice<u8>> = weights
        .iter()
        .map(|w| {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            stream.clone_htod(&bytes).expect("a weight")
        })
        .collect();
    let refs: Vec<&CudaSlice<u8>> = uploaded.iter().collect();
    bound.run(&runner, &staged, &refs).expect("a run");
    let got = bound.read_output(&runner).expect("the output");
    assert_eq!(got.len(), want.len());
    // cuBLASLt's and the attention kernel's summation orders differ from the host's sequential
    // sums; a mis-addressed view or a wrong residual would be off by far more.
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs() / (1.0 + w.abs()))
        .fold(0.0_f32, f32::max);
    assert!(worst < 1e-3, "worst relative difference {worst}");
    // The program adds a position table onto token rows nothing wrote (a real network's patch
    // embedding writes them), so a repeat run in the same arena would add onto the first run's
    // rows. A second, fresh arena gives the repeat the same start and must give the same bits.
    let second_arena = runner
        .alloc_arena(arena.total_bytes)
        .expect("a second arena");
    let mut again = Bound::new(&runner, &program, &arena, BATCH, &second_arena).expect("bound");
    again.run(&runner, &staged, &refs).expect("a second run");
    assert_eq!(again.read_output(&runner).expect("output"), got);
    Ok(())
}

#[test]
fn the_device_runner_matches_the_host_runner_on_the_max_blur_pool() -> Result<(), cudakit::Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let (program, weights, arena) = maxblur();
    let input: Vec<u8> = (0..BATCH * 3 * 54).map(|i| (i * 53 % 251) as u8).collect();
    let want = host::run(&program, &weights, &arena, BATCH, &input).expect("the host run");
    let runtime = std::sync::Arc::new(runtime);
    let runner = Runner::load(&runtime).expect("the areas are built");
    let device_arena = runner.alloc_arena(arena.total_bytes).expect("an arena");
    let mut bound = Bound::new(&runner, &program, &arena, BATCH, &device_arena).expect("bound");
    let mut staged = runner.alloc_input(input.len()).expect("an input buffer");
    runner.upload_input(&input, &mut staged).expect("upload");
    let stream = runner.stream();
    let uploaded: Vec<CudaSlice<u8>> = weights
        .iter()
        .map(|w| {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            stream.clone_htod(&bytes).expect("a weight")
        })
        .collect();
    let refs: Vec<&CudaSlice<u8>> = uploaded.iter().collect();
    bound.run(&runner, &staged, &refs).expect("a run");
    let got = bound.read_output(&runner).expect("the output");
    assert_eq!(got.len(), want.len());
    // The pool is a comparison and the blur nine FP32 terms in the host's order: the figure of
    // `conv_maxblur_f32` in tolerances.toml bounds the difference.
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs() / (1.0 + w.abs()))
        .fold(0.0_f32, f32::max);
    assert!(worst < 1e-5, "worst relative difference {worst}");
    Ok(())
}

/// Runs `program` on the device with `upload` filling the input, against the host runner's answer.
fn device_run(
    (program, weights): (&gpu_nn::net::Program, &[Vec<f32>]),
    arena: &gpu_nn::net::host::Arena,
    batch: usize,
    feed: impl FnOnce(&Runner, &Bound, &mut gpu_nn::net::cuda::DeviceInput),
) -> Result<Vec<f32>, cudakit::Error> {
    let Some(runtime) = open()? else {
        return Ok(Vec::new());
    };
    let runtime = std::sync::Arc::new(runtime);
    let runner = Runner::load(&runtime)
        .and_then(Runner::with_transformer)
        .and_then(Runner::with_clip)
        .expect("the areas are built and cuBLASLt loads");
    let device_arena = runner.alloc_arena(arena.total_bytes).expect("an arena");
    let mut bound = Bound::new(&runner, program, arena, batch, &device_arena).expect("bound");
    let mut staged = runner.alloc_input(64).expect("an input buffer");
    feed(&runner, &bound, &mut staged);
    let stream = runner.stream();
    let uploaded: Vec<CudaSlice<u8>> = weights
        .iter()
        .map(|w| {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            stream.clone_htod(&bytes).expect("a weight")
        })
        .collect();
    let refs: Vec<&CudaSlice<u8>> = uploaded.iter().collect();
    bound.run(&runner, &staged, &refs).expect("a run");
    let got = bound.read_output(&runner).expect("the output");
    bound.run(&runner, &staged, &refs).expect("a second run");
    assert_eq!(bound.read_output(&runner).expect("output"), got);
    Ok(got)
}

#[test]
fn the_device_runner_matches_the_host_runner_on_a_token_program() -> Result<(), cudakit::Error> {
    use crate::clip_programs::{arena_of, token_program};
    let (program, weights) = token_program(true);
    let arena = arena_of(&program, BATCH);
    let ids = [1, 2, 5, 0, 3, 3, 4, 5];
    let want = host::run_tokens(&program, &weights, &arena, BATCH, &ids).expect("the host run");
    let got = device_run(
        (&program, &weights),
        &arena,
        BATCH,
        |runner, bound, staged| {
            bound.upload_ids(runner, &ids, staged).expect("the ids");
        },
    )?;
    if got.is_empty() {
        return Ok(());
    }
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs() / (1.0 + w.abs()))
        .fold(0.0_f32, f32::max);
    assert!(worst < 1e-4, "worst relative difference {worst}");
    // An id outside the vocabulary is refused before anything is queued.
    let runtime = std::sync::Arc::new(open()?.expect("a device"));
    let runner = Runner::load(&runtime)
        .and_then(Runner::with_transformer)
        .and_then(Runner::with_clip)
        .expect("the areas are built");
    let device_arena = runner.alloc_arena(arena.total_bytes).expect("an arena");
    let bound = Bound::new(&runner, &program, &arena, BATCH, &device_arena).expect("bound");
    let mut staged = runner.alloc_input(64).expect("an input buffer");
    assert!(
        bound
            .upload_ids(&runner, &[1, 2, 6, 0, 3, 3, 4, 5], &mut staged)
            .is_err()
    );
    Ok(())
}

#[test]
fn the_device_runner_matches_the_host_runner_on_the_face_steps() -> Result<(), cudakit::Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let (program, weights, arena) = faces();
    let input: Vec<u8> = (0..BATCH * 3 * 16).map(|i| (i * 53 % 251) as u8).collect();
    let want = host::run(&program, &weights, &arena, BATCH, &input).expect("the host run");
    let runtime = std::sync::Arc::new(runtime);
    let runner = Runner::load(&runtime)
        .and_then(Runner::with_linear)
        .expect("the areas are built and cuBLASLt loads");
    let device_arena = runner.alloc_arena(arena.total_bytes).expect("an arena");
    let mut bound = Bound::new(&runner, &program, &arena, BATCH, &device_arena).expect("bound");
    let mut staged = runner.alloc_input(input.len()).expect("an input buffer");
    runner.upload_input(&input, &mut staged).expect("upload");
    let stream = runner.stream();
    let uploaded: Vec<CudaSlice<u8>> = weights
        .iter()
        .map(|w| {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            stream.clone_htod(&bytes).expect("a weight")
        })
        .collect();
    let refs: Vec<&CudaSlice<u8>> = uploaded.iter().collect();
    bound.run(&runner, &staged, &refs).expect("a run");
    let got = bound.read_output(&runner).expect("the output");
    assert_eq!(got.len(), want.len());
    // The convolutions' and the product's summation orders differ from the host's sequential sums;
    // a mis-addressed view, a wrong centring or a missed PReLU would be off by far more.
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs() / (1.0 + w.abs()))
        .fold(0.0_f32, f32::max);
    assert!(worst < 1e-4, "worst relative difference {worst}");
    Ok(())
}

/// A first layer from the planes of a 6 x 9 image into 4 channels, then a 2 x 2 max pool at
/// stride 1 padded at the end (the stem of the OCR networks) and a 2 x 3 mean at stride 2 x 3.
fn windows() -> (
    gpu_nn::net::Program,
    Vec<Vec<f32>>,
    gpu_nn::net::host::Arena,
) {
    use gpu_nn::net::{
        BufferDesc, BufferId, FirstConv, Program, ProgramInput, Step, View, WeightDesc, WeightId,
        Window,
    };
    use gpu_nn::shape::{Activation, WindowMode};
    let view = |buf: u32| View {
        buf: BufferId(buf),
        c_off: 0,
        c: 4,
        row_off: 0,
    };
    let program = Program {
        buffers: vec![
            BufferDesc { rows: 54, c: 4 },
            BufferDesc { rows: 54, c: 4 },
            BufferDesc { rows: 9, c: 4 },
        ],
        weights: vec![WeightDesc { len: 16 }, WeightDesc { len: 4 }],
        steps: vec![
            Step::First(FirstConv {
                dst: view(0),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 4,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::None,
                centred: false,
                in_hw: (6, 9),
            }),
            Step::Window(Window {
                mode: WindowMode::Max,
                src: view(0),
                dst: view(1),
                in_hw: (6, 9),
                window: (2, 2),
                stride: (1, 1),
                pad_end: (1, 1),
            }),
            Step::Window(Window {
                mode: WindowMode::Mean,
                src: view(1),
                dst: view(2),
                in_hw: (6, 9),
                window: (2, 3),
                stride: (2, 3),
                pad_end: (0, 0),
            }),
        ],
        input: ProgramInput::Planes { hw: (6, 9) },
        output: BufferId(2),
    };
    let weights = vec![
        (0..16).map(|j| ((j * 5 % 11) as f32 - 5.0) / 7.0).collect(),
        vec![0.1, -0.2, 0.3, -0.4],
    ];
    let arena = gpu_nn::net::host::Arena {
        offsets: vec![0, 2048, 4096],
        total_bytes: 4096 + 512,
    };
    (program, weights, arena)
}

#[test]
fn the_device_runner_matches_the_host_runner_on_the_window_pools() -> Result<(), cudakit::Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let (program, weights, arena) = windows();
    let input: Vec<u8> = (0..BATCH * 3 * 54).map(|i| (i * 53 % 251) as u8).collect();
    let want = host::run(&program, &weights, &arena, BATCH, &input).expect("the host run");
    let runtime = std::sync::Arc::new(runtime);
    let runner = Runner::load(&runtime).expect("the areas are built");
    let device_arena = runner.alloc_arena(arena.total_bytes).expect("an arena");
    let mut bound = Bound::new(&runner, &program, &arena, BATCH, &device_arena).expect("bound");
    let mut staged = runner.alloc_input(input.len()).expect("an input buffer");
    runner.upload_input(&input, &mut staged).expect("upload");
    let stream = runner.stream();
    let uploaded: Vec<CudaSlice<u8>> = weights
        .iter()
        .map(|w| {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            stream.clone_htod(&bytes).expect("a weight")
        })
        .collect();
    let refs: Vec<&CudaSlice<u8>> = uploaded.iter().collect();
    bound.run(&runner, &staged, &refs).expect("a run");
    let got = bound.read_output(&runner).expect("the output");
    assert_eq!(got.len(), want.len());
    // A maximum is exact and the mean is six FP32 terms and one division: the figure of
    // `conv_window_f32` in tolerances.toml bounds the difference.
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs() / (1.0 + w.abs()))
        .fold(0.0_f32, f32::max);
    assert!(worst < 1e-6, "worst relative difference {worst}");
    Ok(())
}
