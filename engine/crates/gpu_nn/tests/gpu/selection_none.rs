//! The kernels that index with a selection's ids, given ranks with nothing selected, on a real device.
//!
//! A NaN is never selected, so an image whose FP16 pass overflowed (a NaN class score) leaves fewer
//! than `k` ranks, and the rest answer `(u32::MAX, -inf)` (`norm_topk_select`). The gather, the box
//! rows, the extras and the oriented rows must not index with that id: they write a NaN candidate or a
//! zero row, which the host's rerun of the flagged image replaces. Before the guard the box-row kernel
//! trapped (`CUDA_ERROR_LAUNCH_FAILED`) on the first overflowed batch. Each result is compared bit for
//! bit with the host reference (`gpu_nn::reference`), which makes the same choice.
//!
//! Pending wave run: needs `--features kernels`, the `yolo` and `obb` areas built in the pinned builder
//! image and `CUDAKIT_REQUIRE_GPU=1`.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- selection_none`

use cudakit::Error;
use gpu_nn::kernels::obb::{Dims, Obb};
use gpu_nn::kernels::yolo::{Decode, DecodeInputs, RowsDims, Yolo, YoloTask};
use gpu_nn::reference::obb::rows_topk;
use gpu_nn::reference::segpose::rows_extra;
use gpu_nn::reference::select::NONE;
use gpu_nn::reference::yolo::{Ranked, decode_rows, gather_scores};
use gpu_nn::shape::Levels;

use crate::common::values;
use crate::device::open;

const BATCH: usize = 2;
const ANCHORS: usize = 84;
const NC: usize = 3;
const K: usize = 6;

fn levels() -> Levels {
    Levels {
        widths: [8, 4, 2],
        offsets: [0, 64, 80],
        strides: [8.0, 16.0, 32.0],
    }
}

/// Image 0 selects `real` ranks and pads the rest; image 1 selects every rank. `base` is the first
/// id, `stride` the step between ids, `limit` the largest id (anchors for the first selection,
/// candidates for the second).
fn selection(real: usize, (base, stride, limit): (u32, u32, u32)) -> Vec<Ranked> {
    let ranks = |count: usize| -> Ranked {
        (0..K)
            .map(|r| {
                if r < count {
                    ((base + r as u32 * stride) % limit, 0.9 - r as f32 * 0.05)
                } else {
                    NONE
                }
            })
            .collect()
    };
    vec![ranks(real), ranks(K)]
}

fn words(ranked: &[Ranked]) -> Vec<u32> {
    ranked
        .iter()
        .flatten()
        .flat_map(|(id, score)| [*id, score.to_bits()])
        .collect()
}

/// Equal bit for bit, NaN with NaN (the device writes the quiet NaN the host does).
fn same(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
            "{what}[{i}]: device {g} host {w}"
        );
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_gather_and_the_box_rows_of_ranks_with_nothing_selected_are_nan_and_zero() -> Result<(), Error>
{
    let runtime = open()?;
    let stream = runtime.stream();
    let first = selection(2, (5, 11, ANCHORS as u32));
    // The second selection picks candidates of the first's ranks; its tail is the pad too.
    let second = selection(3, (1, 2, (K * NC) as u32));
    let cls = values(BATCH * ANCHORS * NC, 801, 0.0, 1.0);
    let boxes = values(BATCH * ANCHORS * 4, 802, 0.0, 3.0);
    let (d_cls, d_boxes) = (stream.clone_htod(&cls)?, stream.clone_htod(&boxes)?);
    let (d_sel1, d_sel2) = (
        stream.clone_htod(&words(&first))?,
        stream.clone_htod(&words(&second))?,
    );
    let dims = Decode {
        batch: BATCH,
        anchors: ANCHORS,
        nc: NC,
        k: K,
    };
    let kernels = Yolo::load(&runtime)?;
    let mut cand = stream.alloc_zeros::<f32>(BATCH * K * NC)?;
    kernels.gather_scores(
        stream,
        (&d_cls.as_view(), &d_sel1.as_view()),
        &mut cand.as_view_mut(),
        dims,
    )?;
    let ids: Vec<Vec<u32>> = first
        .iter()
        .map(|r| r.iter().map(|(i, _)| *i).collect())
        .collect();
    let want = gather_scores(&cls, ANCHORS, NC, &ids);
    let got = stream.clone_dtoh(&cand)?;
    same(&got, &want, "gather");
    assert!(got[2 * NC..K * NC].iter().all(|v| v.is_nan()));

    let mut out = stream.alloc_zeros::<f32>(BATCH * K * 6)?;
    kernels.decode_rows(
        stream,
        DecodeInputs {
            boxes: &d_boxes.as_view(),
            sel1: &d_sel1.as_view(),
            sel2: &d_sel2.as_view(),
            levels: levels(),
        },
        dims,
        &mut out.as_view_mut(),
    )?;
    let want = decode_rows(&boxes, ANCHORS, NC, &levels(), (&first, &second));
    let got = stream.clone_dtoh(&out)?;
    same(&got, &want, "decode_rows");
    assert!(got[3 * 6..K * 6].iter().all(|v| *v == 0.0), "zero rows");
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_extras_and_the_oriented_rows_of_ranks_with_nothing_selected_are_zero() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let first = selection(2, (5, 11, ANCHORS as u32));
    let second = selection(3, (1, 2, (K * NC) as u32));
    let (d_sel1, d_sel2) = (
        stream.clone_htod(&words(&first))?,
        stream.clone_htod(&words(&second))?,
    );

    let e = 4;
    let rows6 = values(BATCH * K * 6, 803, 0.0, 1.0);
    let extra = values(BATCH * ANCHORS * e, 804, -2.0, 2.0);
    let (d_rows6, d_extra) = (stream.clone_htod(&rows6)?, stream.clone_htod(&extra)?);
    let mut out = stream.alloc_zeros::<f32>(BATCH * K * (6 + e))?;
    YoloTask::load(&runtime)?.rows_extra(
        stream,
        (&d_rows6.as_view(), &d_sel1.as_view(), &d_sel2.as_view()),
        &d_extra.as_view(),
        (
            RowsDims {
                batch: BATCH,
                anchors: ANCHORS,
                nc: NC,
                k: K,
                e,
                stride: 6 + e,
            },
            &mut out.as_view_mut(),
        ),
    )?;
    let want = rows_extra((&rows6, &extra), (ANCHORS, NC, K, e), (&first, &second));
    let got = stream.clone_dtoh(&out)?;
    same(&got, &want, "rows_extra");

    let boxes = values(BATCH * ANCHORS * 5, 805, 0.0, 3.0);
    let d_boxes = stream.clone_htod(&boxes)?;
    let mut out = stream.alloc_zeros::<f32>(BATCH * K * 7)?;
    Obb::load(&runtime)?.rows_topk(
        stream,
        (&d_boxes.as_view(), &d_sel1.as_view(), &d_sel2.as_view()),
        Dims {
            batch: BATCH,
            anchors: ANCHORS,
            nc: NC,
            k: K,
        },
        &mut out.as_view_mut(),
    )?;
    let want = rows_topk(&boxes, (ANCHORS, NC), (&first, &second));
    let got = stream.clone_dtoh(&out)?;
    same(&got, &want, "obb_rows_topk");
    assert!(got[3 * 7..K * 7].iter().all(|v| *v == 0.0), "zero rows");
    Ok(())
}
