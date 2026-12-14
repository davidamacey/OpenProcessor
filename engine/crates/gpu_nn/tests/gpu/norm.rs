//! The `norm` area against the oracle and the emulation.

use cudakit::Error;
use gpu_nn::kernels::norm::{LayerNormParams, Norm, TopkSizes};
use gpu_nn::reference::emulate;
use gpu_nn::reference::norm::softmax;
use gpu_nn::reference::select::{argmax, topk};

use crate::common::{passes, values};
use crate::device::{Host, hosts, open, widened};
use crate::scaled::layernorm_oracle;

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
        let (oracle, scale) =
            layernorm_oracle(&widened::<T>(&x), &widened::<T>(&w), &widened::<T>(&b), EPS);
        let want = T::round(oracle.into_iter());
        let name = format!("norm_layernorm_{}", T::SUFFIX);
        passes(
            &name,
            &format!("{count} rows of {d}"),
            &T::compare_scaled(&got, &want, &scale),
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

/// One row of `n` scores of the kind number `kind`: random with ties, NaN and both zeros; one value
/// throughout; all NaN; both zeros; strictly ascending; strictly descending; minus infinity mixed in.
fn selection_row(kind: usize, n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    (0..n)
        .map(|i| match kind % 7 {
            0 => match next() % 13 {
                0 => f32::NAN,
                1 => f32::NEG_INFINITY,
                2 => -0.0,
                3 => 0.0,
                v => (v % 6) as f32 - 2.0,
            },
            1 => 0.75,
            2 => f32::NAN,
            3 => {
                if next().is_multiple_of(2) {
                    0.0
                } else {
                    -0.0
                }
            }
            4 => i as f32,
            5 => -(i as f32),
            _ => {
                if next().is_multiple_of(5) {
                    f32::NEG_INFINITY
                } else {
                    (next() % 1000) as f32 / 7.0 - 70.0
                }
            }
        })
        .collect()
}

fn selection(runtime: &Rt) -> Result<(), Error> {
    let stream = runtime.stream();
    let k = Norm::load(runtime)?;
    // (row length, rows, k): the 5,000-score rows of the first tests and a row of 7; a detector's
    // 8,400 anchors and its 24,000 candidate scores at k = 300; the largest k; k at and past the
    // row's length; a row of one score.
    for (n, count, k_best) in [
        (5000usize, 4usize, 8usize),
        (7, 5, 3),
        (8400, 8, 300),
        (24_000, 8, 300),
        (700, 7, 512),
        (64, 7, 64),
        (40, 7, 100),
        (1, 3, 1),
        (257, 7, 17),
        (65_536, 3, 300),
    ] {
        let scores: Vec<f32> = (0..count)
            .flat_map(|row| selection_row(row, n, 0xdead_beef ^ (n as u32) ^ (row as u32 * 77)))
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
        assert_eq!(got, want, "norm_topk n {n} rows {count} k {k_best}");
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_norm_kernels_agree_with_the_oracle_in_both_precisions() -> Result<(), Error> {
    let runtime = open()?;
    rows::<u16>(&runtime)?;
    rows::<f32>(&runtime)?;
    selection(&runtime)
}
