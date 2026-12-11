//! The copy kernel on a real device, through `cudakit::Runtime`: the half of the toolchain's
//! done-when that needs a GPU and the artifacts of `cargo xtask kernels build` (pending wave run).
//!
//! Needs `--features kernels`, a built `ncopy` area (`engine/kernels/manifest.toml`) and
//! `CUDAKIT_REQUIRE_GPU=1`, cudakit's own switch for tests that touch a shared device; without the
//! switch the test returns at once. The class is `exact`: every word must equal its source.

use cudakit::Options;
use cudakit::cudarc::driver::{LaunchConfig, PushKernelArg};
use gpu_nn::kernels::{COPY_U32, NnKernels, open_runtime};

#[test]
fn the_copy_kernel_copies_every_word_bit_for_bit() -> Result<(), cudakit::Error> {
    if std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none_or(|value| value != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return Ok(());
    }
    let runtime = open_runtime(0, Options::default())?;
    let function = runtime.load_embedded(NnKernels::Copy)?.function(COPY_U32)?;
    let stream = runtime.stream();
    // A length that is not a multiple of the block size, so the bounds check is exercised.
    let words: Vec<u32> = (0..10_007_u32)
        .map(|index| index.wrapping_mul(2_654_435_761))
        .collect();
    let src = stream.clone_htod(&words)?;
    let mut dst = stream.alloc_zeros::<u32>(words.len())?;
    let (len, n) = (
        words.len() as u64,
        u32::try_from(words.len()).unwrap_or(u32::MAX),
    );
    let mut launch = stream.launch_builder(&function);
    launch.arg(&src).arg(&len).arg(&mut dst).arg(&len).arg(&n);
    // SAFETY: `ncopy_u32(src: &[u32], dst: DisjointSlice<u32>, n: u32)` takes a pointer and a u64
    // length per slice; both buffers hold `n` words and thread `i` writes only word `i`.
    unsafe { launch.launch(LaunchConfig::for_num_elems(n)) }?;
    assert_eq!(stream.clone_dtoh(&dst)?, words);
    Ok(())
}
