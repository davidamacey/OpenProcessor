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
use gpu_nn::reference::conv::first_u8_table;
use gpu_nn::shape::{Activation, ConvShape, Layout};
use half::f16;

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
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_first_layer_writes_the_golden_bytes_of_the_old_kernels() -> Result<(), Error> {
    let runtime = open()?;
    let (f32_bytes, f16_bytes) = run_all(&runtime)?;
    if gpu_parity::inputs::optional("OP_GOLDEN_WRITE").is_some_and(|v| v == "1") {
        write_fixtures(&f32_bytes, &f16_bytes);
        return Ok(());
    }
    assert_golden("f32.bin", &f32_bytes, 4);
    assert_golden("f16.bin", &f16_bytes, 2);
    Ok(())
}

/// A 3 x 3 stride 1 pad 1 layer over `size x size` pixels whose three planes hold every byte
/// value, the weights picking one channel's centre tap per output channel.
fn one_hot_case(size: usize) -> (ConvShape, Vec<u8>, Vec<f32>) {
    let shape = ConvShape {
        batch: 1,
        h: size,
        w: size,
        c_in: 3,
        c_out: 3,
        k: 3,
        stride: 1,
        pad: 1,
    };
    let plane = size * size;
    // Plane `c` holds `(i + 85 c) % 256` at pixel `i`: every byte appears in every plane.
    let bytes: Vec<u8> = (0..3 * plane)
        .map(|j| ((j % plane + 85 * (j / plane)) % 256) as u8)
        .collect();
    let mut weight = vec![0.0f32; 3 * 9 * WC];
    for o in 0..3 {
        weight[(o * 9 + 4) * WC + o] = 1.0;
    }
    (shape, bytes, weight)
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn every_byte_value_reaches_the_sum_as_the_correctly_rounded_quotient() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let conv = Conv::load(&runtime)?;
    let layers = Layers::load(&runtime)?;
    let (shape, bytes, weight) = one_hot_case(16);
    let layout = Layout::dense(16, 16, 3);
    let (d_src, d_w, d_bias) = (
        stream.clone_htod(&bytes)?,
        stream.clone_htod(&weight)?,
        stream.clone_htod(&[0.0f32; 3])?,
    );
    let w16: Vec<u16> = halves(&weight).iter().map(|h| h.to_bits()).collect();
    let d_w16 = stream.clone_htod(&w16)?;
    for centred in [false, true] {
        let table = first_u8_table(centred);
        let mut out = stream.alloc_zeros::<f32>(3 * 256)?;
        conv.conv_first_u8(
            stream,
            &shape,
            &d_src.as_view(),
            (&d_w.as_view(), WC, &d_bias.as_view()),
            (Activation::None, centred),
            (&mut out.as_view_mut(), layout),
        )?;
        let mut out16 = stream.alloc_zeros::<u16>(3 * 256)?;
        layers.first_u8(
            stream,
            &shape,
            &d_src.as_view(),
            (&d_w16.as_view(), WC, &d_bias.as_view()),
            (Activation::None, centred),
            (&mut out16.as_view_mut(), layout),
        )?;
        let (got, got16) = (stream.clone_dtoh(&out)?, stream.clone_dtoh(&out16)?);
        for (i, byte) in bytes.iter().enumerate() {
            // Output pixel `p`, channel `c` reads plane `c` at pixel `p`.
            let (c, p) = (i / 256, i % 256);
            let want = table[usize::from(*byte)];
            assert_eq!(
                got[p * 3 + c].to_bits(),
                want.to_bits(),
                "f32 byte {byte} centred {centred}"
            );
            assert_eq!(
                got16[p * 3 + c],
                f16::from_f32(want).to_bits(),
                "f16 byte {byte} centred {centred}"
            );
        }
    }
    Ok(())
}

/// Every tap of a 3 x 3 window sees 255 (the value 1.0); the first product is `2^24` and the other
/// twenty-six are ones. Added in order, each one rounds back to `2^24` (a tie goes to even), so the
/// sum is `2^24`; added ones first it would be `2^24 + 26`.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_taps_add_in_kernel_row_column_channel_order() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let conv = Conv::load(&runtime)?;
    let shape = ConvShape {
        batch: 1,
        h: 5,
        w: 5,
        c_in: 3,
        c_out: 1,
        k: 3,
        stride: 1,
        pad: 1,
    };
    let bytes = vec![255u8; 3 * 25];
    let mut weight = vec![1.0f32; 9 * WC];
    weight[0] = 16_777_216.0;
    let (d_src, d_w, d_bias) = (
        stream.clone_htod(&bytes)?,
        stream.clone_htod(&weight)?,
        stream.clone_htod(&[0.0f32])?,
    );
    let mut out = stream.alloc_zeros::<f32>(25)?;
    conv.conv_first_u8(
        stream,
        &shape,
        &d_src.as_view(),
        (&d_w.as_view(), WC, &d_bias.as_view()),
        (Activation::None, false),
        (&mut out.as_view_mut(), Layout::dense(5, 5, 1)),
    )?;
    let got = stream.clone_dtoh(&out)?;
    // The centre pixel has all nine taps inside; its first product is the planted one.
    assert_eq!(got[12], 16_777_216.0);
    Ok(())
}

/// With no padding every tap of every window is inside the image. A layer that lost its taps came
/// out of one build with a zero sum for exactly this shape (a 64-bit subtraction of a zero pad),
/// which no shape with padding showed.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_layer_without_padding_sees_every_tap() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let conv = Conv::load(&runtime)?;
    for (h, w, stride) in [(3usize, 3usize, 1usize), (4, 4, 1), (6, 6, 2), (9, 11, 1)] {
        let shape = ConvShape {
            batch: 1,
            h,
            w,
            c_in: 3,
            c_out: 1,
            k: 3,
            stride,
            pad: 0,
        };
        let (oh, ow) = shape.out_size().expect("a valid case");
        let bytes = vec![255u8; 3 * h * w];
        let weight = vec![1.0f32; 9 * WC];
        let (d_src, d_w, d_bias) = (
            stream.clone_htod(&bytes)?,
            stream.clone_htod(&weight)?,
            stream.clone_htod(&[0.0f32])?,
        );
        let mut out = stream.alloc_zeros::<f32>(oh * ow)?;
        conv.conv_first_u8(
            stream,
            &shape,
            &d_src.as_view(),
            (&d_w.as_view(), WC, &d_bias.as_view()),
            (Activation::None, false),
            (&mut out.as_view_mut(), Layout::dense(oh, ow, 1)),
        )?;
        assert_eq!(
            stream.clone_dtoh(&out)?,
            vec![27.0f32; oh * ow],
            "{h} x {w} stride {stride}"
        );
    }
    Ok(())
}
