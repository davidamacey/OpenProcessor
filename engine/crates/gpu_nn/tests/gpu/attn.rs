//! The `attn` area and the L2 row kernel on a real device: each result against the f64 oracle
//! under the kernel's row of `engine/kernels/tolerances.toml` (the device's figure, which with
//! the host emulation's and the oracle's against the framework sets the limit, plan section 7
//! rung 2), and against the host emulation (printed). Pending wave run, as `main.rs` says.

use cudakit::Error;
use cudakit::cudarc::driver::CudaViewMut;
use gpu_nn::kernels::attn::{Attn, Operand, SdpaOperands, Target};
use gpu_nn::kernels::norm::Norm;
use gpu_nn::reference::attn::{SdpaViews, add_rows, rope, sdpa_emulate, sdpa_oracle, set_rows};
use gpu_nn::reference::emulate;
use gpu_nn::reference::norm::l2norm;
use gpu_nn::shape::{Layout, RopeShape, RowsShape, SdpaShape};

use crate::common::{passes, values};
use crate::device::{Host, hosts, open, widened};

type Rt = cudakit::Runtime<gpu_nn::kernels::NnKernels>;

const EPS: f32 = 1e-12;

fn upload<T: Host>(rt: &Rt, v: &[T::H]) -> Result<cudakit::cudarc::driver::CudaSlice<T>, Error> {
    Ok(rt.stream().clone_htod(&T::up(v))?)
}

fn download<T: Host>(
    rt: &Rt,
    v: &cudakit::cudarc::driver::CudaSlice<T>,
) -> Result<Vec<T::H>, Error> {
    Ok(T::down(&rt.stream().clone_dtoh(v)?))
}

fn l2_rows<T: Host>(rt: &Rt, k: &Norm) -> Result<(), Error> {
    for (d, count, seed) in [(64, 120, 61), (300, 30, 62), (1001, 12, 63)] {
        let x = hosts::<T>(&values(d * count, seed, -3.0, 4.0));
        let dx = upload::<T>(rt, &x)?;
        let mut out = rt.stream().alloc_zeros::<T>(x.len())?;
        k.l2norm(rt.stream(), &dx.as_view(), d, EPS, &mut out.as_view_mut())?;
        let got = download::<T>(rt, &out)?;
        let want = T::round(l2norm(&widened::<T>(&x), d, f64::from(EPS)).into_iter());
        let name = format!("norm_l2_{}", T::SUFFIX);
        passes(
            &name,
            &format!("{count} rows of {d}"),
            &T::compare(&got, &want),
        );
        eprintln!(
            "{name} device against emulation: {:?}",
            T::compare(&got, &emulate::l2norm(&x, d, EPS))
        );
    }
    Ok(())
}

fn rope_heads<T: Host>(rt: &Rt, k: &Attn) -> Result<(), Error> {
    let shape = RopeShape {
        batch: 2,
        tokens: 37,
        heads: 4,
        head_dim: 64,
    };
    let layout = Layout {
        pix: 384,
        img: 37 * 384,
    };
    let x = hosts::<T>(&values(2 * 37 * 384, 71, -3.0, 3.0));
    let angles = values(37 * 32, 72, -6.0, 6.0);
    let table = |f: fn(f64) -> f64| -> Vec<f32> {
        (0..37)
            .flat_map(|t| (0..2).flat_map(move |_| (0..32).map(move |j| (t, j))))
            .map(|(t, j)| f(f64::from(angles[t * 32 + j])) as f32)
            .collect()
    };
    let (cos, sin) = (table(f64::cos), table(f64::sin));
    let (dcos, dsin) = (rt.stream().clone_htod(&cos)?, rt.stream().clone_htod(&sin)?);
    let mut dx = upload::<T>(rt, &x)?;
    {
        let mut view: CudaViewMut<'_, T> = dx.as_view_mut();
        k.rope(
            rt.stream(),
            &shape,
            Target {
                data: &mut view,
                layout,
            },
            (&dcos.as_view(), &dsin.as_view()),
        )?;
    }
    let after = download::<T>(rt, &dx)?;
    // Only the rotated channels (the first 256 of each 384-channel row) are compared.
    let want = rope(
        &shape,
        &widened::<T>(&x),
        layout,
        &cos.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
        &sin.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
    );
    let got: Vec<T::H> = (0..2)
        .flat_map(|n| (0..37).flat_map(move |t| (0..256).map(move |c| layout.at(n, t, c))))
        .map(|i| after[i])
        .collect();
    let name = format!("attn_rope_{}", T::SUFFIX);
    passes(
        &name,
        "2 images, 37 tokens, 4 heads of 64",
        &T::compare(&got, &T::round(want.into_iter())),
    );
    Ok(())
}

fn sdpa_cases<T: Host>(rt: &Rt, k: &Attn) -> Result<(), Error> {
    for (batch, lq, lk, heads, head_dim, seed) in [
        (2, 41, 41, 3, 64, 81),
        (2, 1, 257, 2, 128, 82),
        (1, 7, 53, 2, 32, 83),
        // The plate reader (card P3.2): heads of 56 and 28 wide, and its 10 queries over 512 keys.
        (2, 64, 64, 2, 56, 84),
        (2, 10, 512, 4, 28, 85),
        // Staged tiles of 64 keys (heads of 64) and 32 keys (heads of 128): one key past a tile and
        // one query row past a block of 32, so a last partial tile and a partial block both run.
        (2, 33, 65, 2, 64, 86),
        (1, 70, 129, 2, 128, 87),
    ] {
        let c = heads * head_dim;
        let shape = SdpaShape {
            batch,
            lq,
            lk,
            heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            causal: false,
        };
        let q = hosts::<T>(&values(batch * lq * c, seed, -1.5, 1.5));
        let kv = hosts::<T>(&values(batch * lk * 2 * c, seed + 10, -1.5, 1.5));
        let (q_layout, kv_layout) = (
            Layout::dense(lq, 1, c),
            Layout {
                pix: 2 * c,
                img: lk * 2 * c,
            },
        );
        let (dq, dkv) = (upload::<T>(rt, &q)?, upload::<T>(rt, &kv)?);
        let mut out = rt.stream().alloc_zeros::<T>(batch * lq * c)?;
        let (kview, vview) = (dkv.as_view(), dkv.slice(c..));
        k.sdpa(
            rt.stream(),
            &shape,
            SdpaOperands {
                q: Operand {
                    data: &dq.as_view(),
                    layout: q_layout,
                },
                k: Operand {
                    data: &kview,
                    layout: kv_layout,
                },
                v: Operand {
                    data: &vview,
                    layout: kv_layout,
                },
                out: Target {
                    data: &mut out.as_view_mut(),
                    layout: q_layout,
                },
            },
        )?;
        let got = download::<T>(rt, &out)?;
        let (wq, wkv) = (widened::<T>(&q), widened::<T>(&kv));
        let want = sdpa_oracle(
            &shape,
            &SdpaViews {
                q: (&wq[..], q_layout),
                k: (&wkv[..], kv_layout),
                v: (&wkv[c..], kv_layout),
            },
        );
        let name = format!("attn_sdpa_{}", T::SUFFIX);
        passes(
            &name,
            &format!("{batch} images, {lq} queries over {lk} keys, {heads} heads of {head_dim}"),
            &T::compare(&got, &T::round(want.into_iter())),
        );
        eprintln!(
            "{name} device against emulation: {:?}",
            T::compare(
                &got,
                &sdpa_emulate(
                    &shape,
                    &SdpaViews {
                        q: (&q[..], q_layout),
                        k: (&kv[..], kv_layout),
                        v: (&kv[c..], kv_layout)
                    }
                )
            )
        );
    }
    Ok(())
}

fn row_tables<T: Host>(rt: &Rt, k: &Attn) -> Result<(), Error> {
    let shape = RowsShape {
        batch: 2,
        rows: 5,
        c: 37,
    };
    let layout = Layout {
        pix: 37,
        img: 9 * 37,
    };
    let x = hosts::<T>(&values(2 * 9 * 37, 91, -4.0, 4.0));
    let table = hosts::<T>(&values(5 * 37, 92, -2.0, 2.0));
    let dt = upload::<T>(rt, &table)?;
    let mut added = upload::<T>(rt, &x)?;
    k.add_rows(
        rt.stream(),
        &shape,
        Target {
            data: &mut added.as_view_mut(),
            layout,
        },
        &dt.as_view(),
    )?;
    let got = download::<T>(rt, &added)?;
    let want = add_rows(&shape, &x, layout, &table);
    let rows: Vec<T::H> = (0..2)
        .flat_map(|n| (0..5).flat_map(move |r| (0..37).map(move |c| layout.at(n, r, c))))
        .map(|i| got[i])
        .collect();
    passes(
        &format!("attn_addrows_{}", T::SUFFIX),
        "2 images, 5 rows of 37",
        &T::compare(&rows, &want),
    );
    let mut set = upload::<T>(rt, &x)?;
    k.set_rows(
        rt.stream(),
        &shape,
        Target {
            data: &mut set.as_view_mut(),
            layout,
        },
        &dt.as_view(),
    )?;
    let got = download::<T>(rt, &set)?;
    let rows: Vec<T::H> = (0..2)
        .flat_map(|n| (0..5).flat_map(move |r| (0..37).map(move |c| layout.at(n, r, c))))
        .map(|i| got[i])
        .collect();
    passes(
        &format!("attn_setrows_{}", T::SUFFIX),
        "2 images, 5 rows of 37",
        &T::compare(&rows, &set_rows(&shape, &table)),
    );
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_attn_and_l2_kernels_agree_with_the_oracle() -> Result<(), Error> {
    let runtime = open()?;
    let (attn, norm) = (Attn::load(&runtime)?, Norm::load(&runtime)?);
    l2_rows::<u16>(&runtime, &norm)?;
    l2_rows::<f32>(&runtime, &norm)?;
    rope_heads::<u16>(&runtime, &attn)?;
    rope_heads::<f32>(&runtime, &attn)?;
    sdpa_cases::<u16>(&runtime, &attn)?;
    sdpa_cases::<f32>(&runtime, &attn)?;
    row_tables::<u16>(&runtime, &attn)?;
    row_tables::<f32>(&runtime, &attn)
}
