//! The video-conversion kernels (`vprep_nv12_rgb_u8`, `vprep_p016_rgb_u8`) on a device: every case of
//! the fixture must reproduce the bytes of the cubin of `video.cu` (the old kernel), and frames the
//! fixture does not hold must equal the host form bit for bit. Exact, as the tolerance rows say.
//!
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- vprep::`

use cudakit::Error;
use cudakit::cudarc::driver::{DevicePtr, DevicePtrMut};
use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::track::SpanMut;
use gpu_nn::kernels::vprep::{Frame, Vprep};
use gpu_nn::reference::vprep::{Coefficients, Cut, Format, Layout, convert};

use crate::device::open;
use crate::vprep_cases::{CASES, Case, SEED, golden, golden_of, noise};

/// What the kernel writes for `case`, read back.
fn on_the_device(
    runtime: &NnRuntime,
    kernel: &Vprep,
    case: &Case,
    seed: u64,
) -> Result<(Vec<u8>, Vec<u8>), Error> {
    let stream = runtime.stream();
    let layout = case.layout();
    let planes = noise(layout.bytes(), seed);
    let device = stream.clone_htod(&planes)?;
    let mut out = stream.alloc_zeros::<u8>(case.output_len())?;
    {
        let (address, _guard) = device.device_ptr(stream);
        let (target, _written) = out.device_ptr_mut(stream);
        let frame = Frame {
            planes: address,
            layout,
        };
        // SAFETY: `device` holds `layout.bytes()` bytes of planes laid out as `layout` says and stays
        // alive until the copy back below; `out` is the output's size and only this stream uses it.
        unsafe {
            kernel.convert(
                stream,
                &frame,
                (&case.cut, case.turns),
                &case.coefficients(),
                SpanMut::from_device(target, case.output_len()),
            )?;
        }
    }
    Ok((stream.clone_dtoh(&out)?, planes))
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_kernels_reproduce_every_byte_of_the_old_cubin() -> Result<(), Error> {
    let runtime = open()?;
    let kernel = Vprep::load(&runtime)?;
    let all = golden();
    for (n, case) in CASES.iter().enumerate() {
        let (got, _) = on_the_device(&runtime, &kernel, case, SEED)?;
        assert_eq!(got, golden_of(&all, n), "case {n}");
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_kernels_equal_the_host_form_on_other_frames_crops_and_turns() -> Result<(), Error> {
    let runtime = open()?;
    let kernel = Vprep::load(&runtime)?;
    let mut state = 0x1234_5678u32;
    let mut next = move |bound: u32| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state % bound
    };
    for round in 0..60u32 {
        let format = if round % 3 == 0 {
            Format::P016
        } else {
            Format::Nv12
        };
        let coded = (8 + next(180), 6 + next(120));
        let cut = Cut {
            left: next(coded.0 / 3),
            top: next(coded.1 / 3),
            width: 1 + next(coded.0 / 2),
            height: 1 + next(coded.1 / 2),
        };
        let case = Case {
            format,
            coded,
            pad: 2 * next(20) as usize,
            cut,
            turns: next(4),
            matrix: [(0.299, 0.114), (0.2126, 0.0722), (0.2627, 0.0593)][next(3) as usize],
            full_range: next(2) == 1,
        };
        let (got, planes) =
            on_the_device(&runtime, &kernel, &case, 0xABCD_0000 + u64::from(round))?;
        let want = convert(
            &planes,
            &case.layout(),
            &case.cut,
            case.turns,
            &case.coefficients(),
        );
        assert_eq!(got, want, "round {round}: {case:?}");
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_cut_that_leaves_the_picture_is_refused() -> Result<(), Error> {
    let runtime = open()?;
    let kernel = Vprep::load(&runtime)?;
    let stream = runtime.stream();
    let layout = Layout {
        format: Format::Nv12,
        pitch: 16,
        coded_width: 16,
        coded_height: 8,
    };
    let device = stream.clone_htod(&vec![0u8; layout.bytes()])?;
    let mut out = stream.alloc_zeros::<u8>(10 * 8 * 3)?;
    let (address, _guard) = device.device_ptr(stream);
    let (target, _written) = out.device_ptr_mut(stream);
    let frame = Frame {
        planes: address,
        layout,
    };
    let coefficients = Coefficients::new(0.2126, 0.0722, false);
    let too_wide = Cut {
        left: 8,
        top: 0,
        width: 10,
        height: 8,
    };
    // SAFETY: the planes are `layout.bytes()` bytes; the launch is refused before it reaches them.
    let refused = unsafe {
        kernel.convert(
            stream,
            &frame,
            (&too_wide, 0),
            &coefficients,
            // SAFETY: the allocation holds the output's 10 x 8 x 3 bytes.
            SpanMut::from_device(target, 10 * 8 * 3),
        )
    };
    assert!(refused.is_err());
    Ok(())
}
