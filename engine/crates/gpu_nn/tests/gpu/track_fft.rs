//! The 2-D transform of the `track` area on a real device: forward and inverse over several images
//! of both supported sides, against the f64 oracle under the kernel's row of
//! `engine/kernels/tolerances.toml`, and the inverse of the forward against the input.
//! Pending wave run, as `main.rs` says.

use cudakit::Error;
use gpu_nn::kernels::track::Track;
use gpu_nn::reference::track::{fft2, twiddles};

use crate::common::{cmp32, passes, round32, values};
use crate::device::open;

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_transform_matches_the_oracle_and_inverts_on_the_device() -> Result<(), Error> {
    let rt = open()?;
    let k = Track::load(&rt)?;
    let stream = rt.stream();
    for n in [16usize, 32] {
        let items = 5;
        let data = values(items * n * n * 2, 91 + n as u32, -2.0, 2.0);
        let tw = twiddles(n);
        let dtw = stream.clone_htod(&tw)?;
        let mut device = stream.clone_htod(&data)?;
        k.fft2(
            stream,
            &mut device.as_view_mut(),
            &dtw.as_view(),
            (items, n),
            false,
        )?;
        let forward = stream.clone_dtoh(&device)?;
        let mut want: Vec<f64> = data.iter().map(|v| f64::from(*v)).collect();
        let tw64: Vec<f64> = tw.iter().map(|v| f64::from(*v)).collect();
        for image in want.chunks_mut(n * n * 2) {
            fft2(image, &tw64, n, false);
        }
        passes(
            "track_fft2_f32",
            &format!("{items} images {n} x {n}, forward, on the device"),
            &cmp32(&forward, &round32(want.iter().copied())),
        );
        k.fft2(
            stream,
            &mut device.as_view_mut(),
            &dtw.as_view(),
            (items, n),
            true,
        )?;
        let back = stream.clone_dtoh(&device)?;
        passes(
            "track_fft2_f32",
            &format!("{items} images {n} x {n}, inverse of the forward, on the device"),
            &cmp32(&back, &data),
        );
    }
    Ok(())
}
