//! The `norm` area against the oracle and the emulation.

use cudakit::Error;
use gpu_nn::kernels::norm::{LayerNormParams, Norm, TopkSizes};
use gpu_nn::reference::emulate;
use gpu_nn::reference::norm::{layernorm, softmax};
use gpu_nn::reference::select::{argmax, topk};

use crate::common::{passes, values};
use crate::device::{Host, hosts, open, widened};

const EPS: f32 = 1e-5;

type Rt = cudakit::Runtime<gpu_nn::kernels::NnKernels>;

/// Layer norm over rows of 64, 300 (past the block) and 1,001 (odd).
fn layernorm_rows<T: Host>(runtime: &Rt, k: &Norm) -> Result<(), Error> {
    let stream = runtime.stream();
    for (d, count, seed) in [(64, 200, 21), (300, 40, 31), (1001, 20, 41)] {
        let x = hosts::<T>(&values(d * count, seed, -3.0, 4.0));
        let w = hosts::<T>(&values(d, seed + 1, 0.5, 1.5));
        let b = hosts::<T>(&values(d, seed + 2, -0.5, 0.5));
        let (dx, dw, db) = (
            stream.clone_htod(&T::up(&x))?,
            stream.clone_htod(&T::up(&w))?,
            stream.clone_htod(&T::up(&b))?,
        );
        let mut out = stream.alloc_zeros::<T>(x.len())?;
        k.layernorm(
            stream,
            &dx.as_view(),
            LayerNormParams {
                w: &dw.as_view(),
                b: &db.as_view(),
                eps: EPS,
            },
            &mut out.as_view_mut(),
        )?;
        let got = T::down(&stream.clone_dtoh(&out)?);
        let want = T::round(
            layernorm(
                &widened::<T>(&x),
                &widened::<T>(&w),
                &widened::<T>(&b),
                f64::from(EPS),
            )
            .into_iter(),
        );
        let name = format!("norm_layernorm_{}", T::SUFFIX);
        passes(
            &name,
            &format!("{count} rows of {d}"),
            &T::compare(&got, &want),
        );
        eprintln!(
            "{name} device against emulation: {:?}",
            T::compare(&got, &emulate::layernorm(&x, &w, &b, EPS))
        );
    }
    Ok(())
}

/// Softmax rows of 2, 33, 300 and 1,001 logits, and rows of 33 logits near 100.
fn softmax_rows<T: Host>(runtime: &Rt, k: &Norm) -> Result<(), Error> {
    let stream = runtime.stream();
    for (d, count, seed, spread) in [
        (2, 400, 51, 6.0),
        (33, 200, 52, 6.0),
        (300, 40, 53, 3.0),
        (1001, 20, 54, 3.0),
        (33, 50, 55, 100.0),
    ] {
        let x = hosts::<T>(&values(d * count, seed, -spread, spread));
        let dx = stream.clone_htod(&T::up(&x))?;
        let mut out = stream.alloc_zeros::<T>(x.len())?;
        k.softmax(stream, &dx.as_view(), d, &mut out.as_view_mut())?;
        let got = T::down(&stream.clone_dtoh(&out)?);
        let want = T::round(softmax(&widened::<T>(&x), d).into_iter());
        let name = format!("norm_softmax_{}", T::SUFFIX);
        passes(
            &name,
            &format!("{count} rows of {d}, spread {spread}"),
            &T::compare(&got, &want),
        );
        eprintln!(
            "{name} device against emulation: {:?}",
            T::compare(&got, &emulate::softmax(&x, d))
        );
    }
    Ok(())
}

/// Arg-max over rows with ties, -inf and NaN, wider than the block.
fn argmax_rows<T: Host>(runtime: &Rt, k: &Norm) -> Result<(), Error> {
    let stream = runtime.stream();
    for d in [1usize, 7, 300, 1001] {
        let mut state = 0x9e37_79b9u32 ^ d as u32;
        let row: Vec<f32> = (0..d * 9)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                match state % 11 {
                    0 => f32::NAN,
                    1 => f32::NEG_INFINITY,
                    v => (v % 5) as f32 - 2.0,
                }
            })
            .collect();
        let x = hosts::<T>(&row);
        let dx = stream.clone_htod(&T::up(&x))?;
        let mut index = stream.alloc_zeros::<u32>(9)?;
        let mut value = stream.alloc_zeros::<f32>(9)?;
        k.argmax(
            stream,
            &dx.as_view(),
            d,
            &mut index.as_view_mut(),
            &mut value.as_view_mut(),
        )?;
        let got: Vec<(u32, u32)> = stream
            .clone_dtoh(&index)?
            .into_iter()
            .zip(stream.clone_dtoh(&value)?)
            .map(|(i, v)| (i, v.to_bits()))
            .collect();
        let decoded: Vec<f32> = x
            .iter()
            .map(|v| gpu_nn::reference::storage::Storage::load(*v))
            .collect();
        let want: Vec<(u32, u32)> = argmax(&decoded, d)
            .into_iter()
            .map(|(i, v)| (i, v.to_bits()))
            .collect();
        assert_eq!(got, want, "norm_argmax_{} d {d}", T::SUFFIX);
    }
    Ok(())
}

fn rows<T: Host>(runtime: &Rt) -> Result<(), Error> {
    let k = Norm::load(runtime)?;
    layernorm_rows::<T>(runtime, &k)?;
    softmax_rows::<T>(runtime, &k)?;
    argmax_rows::<T>(runtime, &k)
}

fn selection(runtime: &Rt) -> Result<(), Error> {
    let stream = runtime.stream();
    let k = Norm::load(runtime)?;
    // Rows of 5,000 scores (three chunks of 2,048) and of 7, k = 8 and 3.
    for (n, count, k_best) in [(5000usize, 4usize, 8usize), (7, 5, 3)] {
        let mut state = 0xdead_beefu32 ^ n as u32;
        let scores: Vec<f32> = (0..n * count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                if state.is_multiple_of(13) {
                    f32::NAN
                } else {
                    (state % 97) as f32 - 40.0
                }
            })
            .collect();
        let sizes = TopkSizes::new(count, n, k_best)?;
        let ds = stream.clone_htod(&scores)?;
        let mut partial = stream.alloc_zeros::<u64>(sizes.partial)?;
        let mut out = stream.alloc_zeros::<u32>(sizes.out)?;
        k.topk(
            stream,
            &ds.as_view(),
            n,
            k_best,
            &mut partial.as_view_mut(),
            &mut out.as_view_mut(),
        )?;
        let words = stream.clone_dtoh(&out)?;
        let got: Vec<(u32, u32)> = words.chunks(2).map(|pair| (pair[0], pair[1])).collect();
        let want: Vec<(u32, u32)> = topk(&scores, n, k_best)
            .into_iter()
            .map(|(i, v)| (i, v.to_bits()))
            .collect();
        assert_eq!(got, want, "norm_topk n {n} k {k_best}");
    }
    Ok(())
}

#[test]
fn the_norm_kernels_agree_with_the_oracle_in_both_precisions() -> Result<(), Error> {
    let Some(runtime) = open()? else {
        return Ok(());
    };
    rows::<u16>(&runtime)?;
    rows::<f32>(&runtime)?;
    selection(&runtime)
}
