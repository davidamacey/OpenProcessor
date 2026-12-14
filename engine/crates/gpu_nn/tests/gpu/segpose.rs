//! The segmentation and pose kernels of the `yolo` area on a real device (card P4.1, K11): each kernel
//! against the f64 oracle under its row of `engine/kernels/tolerances.toml` (the device's figure, which sets
//! the provisional limits for good), and against the host emulation (printed).
//!
//! Pending wave run: needs `--features kernels`, the `yolo` area built in the pinned builder image and
//! `CUDAKIT_REQUIRE_GPU=1`.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- segpose`

use cudakit::Error;
use gpu_nn::kernels::conv::Operand;
use gpu_nn::kernels::yolo::{MaskDims, Target, YoloTask};
use gpu_nn::reference::segpose::{convt2, keypoints, mask_logits, masks, unpack};
use gpu_nn::shape::{KeypointForm, Layout, Levels, MapShape};

use crate::common::{cmp32, passes, round32, values, wide32};
use crate::device::open;

const BATCH: usize = 2;
const ANCHORS: usize = 84;

fn levels() -> Levels {
    Levels {
        widths: [8, 4, 2],
        offsets: [0, 64, 80],
        strides: [8.0, 16.0, 32.0],
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_transposed_convolution_matches_the_oracle() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let (h, w, c) = (5, 6, 24);
    let shape = MapShape {
        batch: BATCH,
        h,
        w,
        c,
    };
    let src = values(BATCH * h * w * c, 601, -2.0, 2.0);
    let weight = values(4 * c * c, 602, -0.4, 0.4);
    let bias = values(c, 603, -0.5, 0.5);
    let (d_src, d_w, d_b) = (
        stream.clone_htod(&src)?,
        stream.clone_htod(&weight)?,
        stream.clone_htod(&bias)?,
    );
    let mut out = stream.alloc_zeros::<f32>(BATCH * 4 * h * w * c)?;
    YoloTask::load(&runtime)?.convt2(
        stream,
        &shape,
        Operand {
            data: &d_src.as_view(),
            layout: Layout::dense(h, w, c),
        },
        (&d_w.as_view(), &d_b.as_view()),
        (
            (c, c),
            Target {
                data: &mut out.as_view_mut(),
                layout: Layout::dense(2 * h, 2 * w, c),
            },
        ),
    )?;
    let got = stream.clone_dtoh(&out)?;
    let layout = Layout::dense(h, w, c);
    let want = round32(
        convt2(
            &shape,
            &wide32(&src),
            layout,
            (&wide32(&weight), &wide32(&bias)),
            (c, c),
        )
        .into_iter(),
    );
    passes("yolo_convt2_f32", "2 x 5 x 6 x 24", &cmp32(&got, &want));
    eprintln!(
        "yolo_convt2_f32 device against emulation: {:?}",
        cmp32(
            &got,
            &convt2(&shape, &src, layout, (&weight, &bias), (c, c))
        )
    );
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_keypoint_decode_matches_the_oracle_in_both_forms() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let kernels = YoloTask::load(&runtime)?;
    for (form, dims, nk) in [(KeypointForm::Plain, 3, 15), (KeypointForm::Scaled, 2, 8)] {
        let raw = values(BATCH * ANCHORS * nk, 611, -3.0, 3.0);
        let d_raw = stream.clone_htod(&raw)?;
        let mut out = stream.alloc_zeros::<f32>(BATCH * ANCHORS * nk)?;
        kernels.keypoints(
            stream,
            &d_raw.as_view(),
            ((BATCH, ANCHORS, nk), (dims, form), levels()),
            &mut out.as_view_mut(),
        )?;
        let got = stream.clone_dtoh(&out)?;
        let want = round32(
            keypoints(&wide32(&raw), (BATCH, ANCHORS, nk), (dims, form), &levels()).into_iter(),
        );
        passes("yolo_kpts_f32", &format!("{form:?}"), &cmp32(&got, &want));
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_masks_match_the_oracle() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let kernels = YoloTask::load(&runtime)?;
    let (nm, k, proto, out_hw) = (6usize, 3usize, (8usize, 8usize), (32usize, 32usize));
    let words = out_hw.0 * out_hw.1 / 4;
    let stride = 6 + nm + words;
    let protos = values(BATCH * proto.0 * proto.1 * nm, 631, -1.5, 1.5);
    let mut rows = vec![0.0f32; BATCH * k * stride];
    for (i, row) in rows.chunks_mut(stride).enumerate() {
        let xy = values(2, 640 + i as u32, 0.0, 12.0);
        let wh = values(2, 660 + i as u32, 18.0, 30.0);
        row[..6].copy_from_slice(&[xy[0], xy[1], xy[0] + wh[0], xy[1] + wh[1], 0.9, 0.0]);
        row[6..6 + nm].copy_from_slice(&values(nm, 680 + i as u32, -1.0, 1.0));
    }
    let dims = MaskDims {
        batch: BATCH,
        k,
        nm,
        proto_hw: proto,
        out_hw,
        row_stride: stride,
    };
    let texels = proto.0 * proto.1;
    let (d_protos, d_rows) = (stream.clone_htod(&protos)?, stream.clone_htod(&rows)?);
    let mut logits = stream.alloc_zeros::<f32>(BATCH * k * texels)?;
    kernels.mask_logits(
        stream,
        (&d_protos.as_view(), Layout::dense(proto.0, proto.1, nm)),
        &d_rows.as_view(),
        (dims, &mut logits.as_view_mut()),
    )?;
    let got_logits = stream.clone_dtoh(&logits)?;
    let layout = Layout::dense(proto.0, proto.1, nm);
    let want_logits = round32(
        mask_logits(
            (&wide32(&protos), layout),
            (&wide32(&rows), stride),
            (BATCH, k, texels, nm),
        )
        .into_iter(),
    );
    passes(
        "yolo_mask_logits_f32",
        "2 x 3 masks",
        &cmp32(&got_logits, &want_logits),
    );
    let mut packed = stream.alloc_zeros::<u32>(BATCH * k * stride)?;
    kernels.masks(
        stream,
        (&logits.as_view(), &d_rows.as_view()),
        (dims, 6 + nm, &mut packed.as_view_mut()),
    )?;
    let words_out = stream.clone_dtoh(&packed)?;
    let pixels = out_hw.0 * out_hw.1;
    let mut got = Vec::new();
    for row in words_out.chunks(stride) {
        got.extend(unpack(&row[6 + nm..], pixels).into_iter().map(f32::from));
    }
    let want_words = masks(
        &wide32(&got_logits),
        (&wide32(&rows), stride),
        (BATCH, k),
        (proto, out_hw),
    );
    let want: Vec<f32> = want_words
        .chunks(words)
        .flat_map(|m| unpack(m, pixels))
        .map(f32::from)
        .collect();
    passes(
        "yolo_masks_f32",
        "2 x 3 masks of 32 x 32",
        &cmp32(&got, &want),
    );
    Ok(())
}
