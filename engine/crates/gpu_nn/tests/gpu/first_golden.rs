//! The first layer (`conv_first_u8_f32`, `convmma_first_u8_f16`) against the golden bytes of the
//! kernel as it was before plan 06 K1 (lane v8-vp-kernels): every case of
//! `tests/common/first_cases.rs`, run on a device, must reproduce the committed output byte for
//! byte, including the bytes of a wide destination view that the kernel must not touch.
//!
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- --nocapture first_golden::`
//! (`OP_GOLDEN_WRITE=1` writes the fixtures; use it only on a build of the old kernels).

use cudakit::Error;
use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::conv::Conv;
use gpu_nn::kernels::convmma_layers::Layers;

use crate::common::halves;
use crate::device::open;
use crate::first_cases::{WC, cases, fixture, golden, inputs, layout_of};

/// The start of every case's bytes in a stream of elements of `width` bytes.
fn offsets(width: usize) -> Vec<(usize, &'static str)> {
    let mut at = 0;
    cases()
        .iter()
        .map(|c| {
            let (layout, oh, ow) = layout_of(c);
            let start = at;
            at += c.shape.batch * oh * ow * layout.pix * width;
            (start, c.name)
        })
        .collect()
}

/// Panics, naming the first differing case and element, unless `got` equals fixture `file`
/// (elements of `width` bytes).
fn assert_golden(file: &str, got: &[u8], width: usize) {
    let want = golden(file);
    assert_eq!(got.len(), want.len(), "{file}: length");
    if got == want {
        return;
    }
    let first = got
        .iter()
        .zip(&want)
        .position(|(a, b)| a != b)
        .expect("a difference");
    let (start, name) = *offsets(width)
        .iter()
        .rev()
        .find(|(start, _)| *start <= first)
        .expect("a case");
    let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    panic!(
        "{file}: {differing} bytes differ from the golden; first at byte {first}, case \"{name}\" element {}",
        (first - start) / width
    );
}

/// What the two kernels write for every case, concatenated: FP32 bytes, FP16 bytes.
fn run_all(runtime: &NnRuntime) -> Result<(Vec<u8>, Vec<u8>), Error> {
    let stream = runtime.stream();
    let conv = Conv::load(runtime)?;
    let layers = Layers::load(runtime)?;
    let (mut f32_bytes, mut f16_bytes) = (Vec::new(), Vec::new());
    for (n, c) in cases().iter().enumerate() {
        let s = &c.shape;
        let (layout, oh, ow) = layout_of(c);
        let (bytes, weight, bias) = inputs(n, c);
        let d_src = stream.clone_htod(&bytes)?;
        let d_bias = stream.clone_htod(&bias)?;
        let total = s.batch * oh * ow * layout.pix;

        let d_w = stream.clone_htod(&weight)?;
        let mut out = stream.alloc_zeros::<f32>(total)?;
        conv.conv_first_u8(
            stream,
            s,
            &d_src.as_view(),
            (&d_w.as_view(), WC, &d_bias.as_view()),
            (c.act, c.centred),
            (&mut out.as_view_mut(), layout),
        )?;
        for v in stream.clone_dtoh(&out)? {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let halves_bits: Vec<u16> = halves(&weight).iter().map(|h| h.to_bits()).collect();
        let d_w16 = stream.clone_htod(&halves_bits)?;
        let mut out16 = stream.alloc_zeros::<u16>(total)?;
        layers.first_u8(
            stream,
            s,
            &d_src.as_view(),
            (&d_w16.as_view(), WC, &d_bias.as_view()),
            (c.act, c.centred),
            (&mut out16.as_view_mut(), layout),
        )?;
        for v in stream.clone_dtoh(&out16)? {
            f16_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok((f32_bytes, f16_bytes))
}

fn write_fixtures(f32_bytes: &[u8], f16_bytes: &[u8]) {
    for (file, bytes) in [("f32.bin", f32_bytes), ("f16.bin", f16_bytes)] {
        let path = fixture(file);
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("a fixture directory");
        std::fs::write(&path, bytes).expect("write the fixture");
        eprintln!("wrote {} ({} bytes)", path.display(), bytes.len());
    }
}

#[test]
fn the_first_layer_writes_the_golden_bytes_of_the_old_kernels() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    let (f32_bytes, f16_bytes) = run_all(&runtime)?;
    if std::env::var_os("OP_GOLDEN_WRITE").is_some_and(|v| v == "1") {
        write_fixtures(&f32_bytes, &f16_bytes);
        return Ok(());
    }
    assert_golden("f32.bin", &f32_bytes, 4);
    assert_golden("f16.bin", &f16_bytes, 2);
    Ok(())
}
