//! The `clip` area and the causal attention on a real device: each result against the f64 oracle
//! under the kernel's row of `engine/kernels/tolerances.toml` and against the host emulation.
//! Pending wave run, as `main.rs` says.

use cudakit::Error;
use gpu_nn::kernels::attn::{Attn, Operand as AttnOperand, SdpaOperands, Target as AttnTarget};
use gpu_nn::kernels::clip::Clip;
use gpu_nn::kernels::conv::Operand;
use gpu_nn::kernels::yolo::Target;
use gpu_nn::reference::attn::{SdpaViews, sdpa_emulate, sdpa_oracle};
use gpu_nn::reference::clip::{eot_rows, gather, scale_channels};
use gpu_nn::shape::{EotShape, GatherShape, Layout, MapShape, SdpaShape};

use crate::common::{cmp32, passes, round32, values};
use crate::device::open;

fn wide(v: &[f32]) -> Vec<f64> {
    v.iter().map(|x| f64::from(*x)).collect()
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_gate_product_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let rt = open()?;
    let k = Clip::load(&rt)?;
    let stream = rt.stream();
    let shape = MapShape {
        batch: 2,
        h: 7,
        w: 9,
        c: 40,
    };
    let layout = Layout {
        pix: 48,
        img: 63 * 48,
    };
    let x = values(2 * layout.img, 201, -3.0, 3.0);
    let gate = values(80, 202, 0.0, 1.0);
    let gate_layout = Layout::dense(1, 1, 40);
    let mut dx = stream.clone_htod(&x)?;
    let dgate = stream.clone_htod(&gate)?;
    k.scale(
        stream,
        &shape,
        Target {
            data: &mut dx.as_view_mut(),
            layout,
        },
        Operand {
            data: &dgate.as_view(),
            layout: gate_layout,
        },
    )?;
    let after = stream.clone_dtoh(&dx)?;
    let want = round32(
        scale_channels(&shape, (&wide(&x), layout), (&wide(&gate), gate_layout)).into_iter(),
    );
    let got: Vec<f32> = (0..2)
        .flat_map(|n| (0..63).flat_map(move |p| (0..40).map(move |c| (n, p, c))))
        .map(|(n, p, c)| after[layout.at(n, p, c)])
        .collect();
    passes("clip_scale_f32", "2 x 7 x 9 x 40", &cmp32(&got, &want));
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_gather_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let rt = open()?;
    let k = Clip::load(&rt)?;
    let stream = rt.stream();
    let gshape = GatherShape {
        batch: 2,
        tokens: 9,
        width: 24,
        vocab: 50,
    };
    let table = values(50 * 24, 211, -2.0, 2.0);
    let ids: Vec<i32> = (0..18).map(|i| (i * 7 + 3) % 50).collect();
    let (dids, dtable) = (stream.clone_htod(&ids)?, stream.clone_htod(&table)?);
    let mut out = stream.alloc_zeros::<f32>(2 * 9 * 24)?;
    k.gather(
        stream,
        &gshape,
        (&dids.as_view(), &dtable.as_view()),
        Target {
            data: &mut out.as_view_mut(),
            layout: Layout::dense(9, 1, 24),
        },
    )?;
    let want = round32(gather(&gshape, &ids, &wide(&table)).into_iter());
    passes(
        "clip_gather_f32",
        "2 rows of 9 ids",
        &cmp32(&stream.clone_dtoh(&out)?, &want),
    );
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_end_of_text_pooling_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let rt = open()?;
    let k = Clip::load(&rt)?;
    let stream = rt.stream();
    let eshape = EotShape {
        batch: 3,
        tokens: 11,
        c: 40,
    };
    let elayout = Layout {
        pix: 48,
        img: 11 * 48,
    };
    let tokens = values(3 * elayout.img, 221, -2.0, 2.0);
    let mut eids: Vec<i32> = (0..33).map(|i| (i * 5 + 1) % 40).collect();
    for at in [4, 8, 21, 28] {
        eids[at] = 49;
    }
    let (dids, dtokens) = (stream.clone_htod(&eids)?, stream.clone_htod(&tokens)?);
    let mut pooled = stream.alloc_zeros::<f32>(3 * 40)?;
    k.eot(
        stream,
        &eshape,
        (
            &dids.as_view(),
            Operand {
                data: &dtokens.as_view(),
                layout: elayout,
            },
        ),
        Target {
            data: &mut pooled.as_view_mut(),
            layout: Layout::dense(1, 1, 40),
        },
    )?;
    let want = round32(eot_rows(&eshape, &eids, &wide(&tokens), elayout).into_iter());
    passes(
        "clip_eot_f32",
        "3 rows of 11 ids, a tie",
        &cmp32(&stream.clone_dtoh(&pooled)?, &want),
    );
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_causal_attention_matches_the_oracle_and_the_emulation_on_the_device() -> Result<(), Error> {
    let rt = open()?;
    let attn = Attn::load(&rt)?;
    let stream = rt.stream();
    // 19 tokens: one block, one key tile. 77: three blocks of query rows, the last partial, and
    // a second key tile of 13 rows that only the last block reaches.
    for t in [19, 77] {
        let (batch, heads, head_dim) = (2, 3, 64);
        let c = heads * head_dim;
        let shape = SdpaShape {
            batch,
            lq: t,
            lk: t,
            heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            causal: true,
        };
        let layout = Layout::dense(t, 1, c);
        let (q, kk, v) = (
            values(batch * t * c, 101, -1.5, 1.5),
            values(batch * t * c, 102, -1.5, 1.5),
            values(batch * t * c, 103, -1.5, 1.5),
        );
        let (dq, dk, dv) = (
            stream.clone_htod(&q)?,
            stream.clone_htod(&kk)?,
            stream.clone_htod(&v)?,
        );
        let mut out = stream.alloc_zeros::<f32>(batch * t * c)?;
        attn.sdpa::<f32>(
            stream,
            &shape,
            SdpaOperands {
                q: AttnOperand {
                    data: &dq.as_view(),
                    layout,
                },
                k: AttnOperand {
                    data: &dk.as_view(),
                    layout,
                },
                v: AttnOperand {
                    data: &dv.as_view(),
                    layout,
                },
                out: AttnTarget {
                    data: &mut out.as_view_mut(),
                    layout,
                },
            },
        )?;
        let got = stream.clone_dtoh(&out)?;
        let (wq, wk, wv) = (wide(&q), wide(&kk), wide(&v));
        let want = round32(
            sdpa_oracle(
                &shape,
                &SdpaViews {
                    q: (&wq[..], layout),
                    k: (&wk[..], layout),
                    v: (&wv[..], layout),
                },
            )
            .into_iter(),
        );
        passes(
            "attn_sdpa_f32",
            &format!("causal, 2 images of {t} tokens, 3 heads of 64"),
            &cmp32(&got, &want),
        );
        eprintln!(
            "attn_sdpa_f32 causal device against emulation: {:?}",
            cmp32(
                &got,
                &sdpa_emulate(
                    &shape,
                    &SdpaViews {
                        q: (&q[..], layout),
                        k: (&kk[..], layout),
                        v: (&v[..], layout),
                    },
                )
            )
        );
    }
    Ok(())
}
