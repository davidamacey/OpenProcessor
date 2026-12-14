//! The letterbox kernel (`vprep_letterbox_u8`) on a device: every case of the fixture must
//! reproduce the canvas of the cubin of `prep.cu` (the old kernel), and eight canvases filled by one
//! launch from one frame must each equal the host form bit for bit. Exact, as the tolerance row says.
//!
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- vprep_letterbox::`

use cudakit::Error;
use cudakit::cudarc::driver::{CudaSlice, DevicePtr};
use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::vprep::{CanvasPlan, MAX_CANVASES, Vprep, WeightSet};
use gpu_nn::reference::vprep::letterbox;

use crate::device::open;
use crate::letterbox_cases::{Blob, Letterbox, cases};
use crate::vprep_cases::noise;

/// A case's canvas and weights on the device.
struct Uploaded {
    out: CudaSlice<u8>,
    x: CudaSlice<u8>,
    y: CudaSlice<u8>,
}

fn upload(runtime: &NnRuntime, c: &Letterbox) -> Result<Uploaded, Error> {
    let stream = runtime.stream();
    Ok(Uploaded {
        out: stream.alloc_zeros::<u8>(3 * c.canvas_size.0 * c.canvas_size.1)?,
        x: stream.clone_htod(&c.x.bytes)?,
        y: stream.clone_htod(&c.y.bytes)?,
    })
}

fn plan(runtime: &NnRuntime, c: &Letterbox, u: &Uploaded) -> CanvasPlan {
    let stream = runtime.stream();
    let (dst, _) = u.out.device_ptr(stream);
    let (x, _) = u.x.device_ptr(stream);
    let (y, _) = u.y.device_ptr(stream);
    let set = |address: u64, b: &Blob| WeightSet {
        address,
        n: b.n as u32,
        kmax: b.kmax as u32,
    };
    CanvasPlan {
        dst,
        plane_stride: (c.canvas_size.0 * c.canvas_size.1) as i64,
        width: c.canvas_size.0 as u32,
        height: c.canvas_size.1 as u32,
        window: c.window.map(|v| v as u32),
        fill: c.fill,
        roi: c.roi.map(|v| v as i32),
        x: set(x, &c.x),
        y: set(y, &c.y),
    }
}

/// Runs `canvases` from `frame` (width, height, bytes) in one launch and reads each back.
fn launch(
    runtime: &NnRuntime,
    kernel: &Vprep,
    frame: (usize, usize, &[u8]),
    cases: &[&Letterbox],
) -> Result<Vec<Vec<u8>>, Error> {
    let stream = runtime.stream();
    let mut uploaded = Vec::new();
    for c in cases {
        uploaded.push(upload(runtime, c)?);
    }
    let plans: Vec<CanvasPlan> = cases
        .iter()
        .zip(&uploaded)
        .map(|(c, u)| plan(runtime, c, u))
        .collect();
    let words: Vec<u64> = plans.iter().flat_map(CanvasPlan::words).collect();
    let d_words = stream.clone_htod(&words)?;
    let d_frame = stream.clone_htod(frame.2)?;
    let (address, _guard) = d_frame.device_ptr(stream);
    // SAFETY: `d_frame` holds `frame.0 x frame.1` RGB bytes and, like every canvas and weight
    // upload above, stays alive until the copies back below; the canvases do not overlap and each
    // weight set is the packed blob of its window.
    unsafe {
        kernel.letterbox(
            stream,
            (address, frame.0 as u32, frame.1 as u32),
            &plans,
            &d_words.as_view(),
        )?;
    }
    let mut canvases_out = Vec::new();
    for u in &uploaded {
        canvases_out.push(stream.clone_dtoh(&u.out)?);
    }
    Ok(canvases_out)
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_kernel_reproduces_every_canvas_of_the_old_cubin() -> Result<(), Error> {
    let runtime = open()?;
    let kernel = Vprep::load(&runtime)?;
    for (n, c) in cases().iter().enumerate() {
        let frame = noise(c.frame_size.0 * c.frame_size.1 * 3, c.seed);
        let got = launch(
            &runtime,
            &kernel,
            (c.frame_size.0, c.frame_size.1, &frame),
            &[c],
        )?;
        assert_eq!(got[0], c.canvas, "case {n}");
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn eight_canvases_of_one_launch_equal_the_host_form() -> Result<(), Error> {
    let runtime = open()?;
    let kernel = Vprep::load(&runtime)?;
    let all = cases();
    assert_eq!(all.len(), MAX_CANVASES);
    // One frame for all of them: the weights of the others name positions in their own frames, and
    // a position outside this one adds nothing, which the host form does the same.
    let first = &all[0];
    let size = first.frame_size;
    let frame = noise(size.0 * size.1 * 3, first.seed);
    let refs: Vec<&Letterbox> = all.iter().collect();
    let got = launch(&runtime, &kernel, (size.0, size.1, &frame), &refs)?;
    for (n, (c, g)) in all.iter().zip(&got).enumerate() {
        assert_eq!(*g, letterbox(&frame, size, &c.canvas()), "canvas {n}");
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_launch_with_a_window_outside_its_canvas_or_too_many_canvases_is_refused() -> Result<(), Error>
{
    let runtime = open()?;
    let kernel = Vprep::load(&runtime)?;
    let all = cases();
    let c = &all[0];
    let frame = noise(c.frame_size.0 * c.frame_size.1 * 3, c.seed);
    let stream = runtime.stream();
    let u = upload(&runtime, c)?;
    let good = plan(&runtime, c, &u);
    let d_frame = stream.clone_htod(&frame)?;
    let (address, _guard) = d_frame.device_ptr(stream);
    let run = |plans: &[CanvasPlan]| {
        let words: Vec<u64> = plans.iter().flat_map(CanvasPlan::words).collect();
        let d = stream.clone_htod(&words)?;
        // SAFETY: the launch is refused before it reaches the frame or the canvases.
        unsafe {
            kernel.letterbox(
                stream,
                (address, c.frame_size.0 as u32, c.frame_size.1 as u32),
                plans,
                &d.as_view(),
            )
        }
    };
    let mut off = good;
    off.window[0] = off.width;
    assert!(run(&[off]).is_err());
    assert!(run(&vec![good; MAX_CANVASES + 1]).is_err());
    assert!(run(&[]).is_err());
    Ok(())
}
