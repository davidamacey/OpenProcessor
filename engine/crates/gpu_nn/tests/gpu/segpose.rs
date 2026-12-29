//! The segmentation and pose kernels of the `yolo` area on a real device (card P4.1, K11): each kernel
//! against the f64 oracle under its row of `engine/kernels/tolerances.toml` (the device's figure, which sets
//! the provisional limits for good), and against the host emulation (printed). The mask grid is class
//! `exact`: the card's bytes against the FP32 host reference, over the cases of the host test `mask_grid.rs`
//! and random maps of real size.
//!
//! Pending wave run: needs `--features kernels`, the `yolo` area built in the pinned builder image and
//! `CUDAKIT_REQUIRE_GPU=1`.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- segpose`

use std::sync::Arc;

use cudakit::Error;
use cudakit::cudarc::driver::CudaStream;
use gpu_nn::kernels::conv::Operand;
use gpu_nn::kernels::yolo::{MaskDims, MaskGrid, MaskGridDims, Target, YoloTask};
use gpu_nn::reference::segpose::{MASK_GRID_BYTES, convt2, keypoints, mask_logits, masks, unpack};
use gpu_nn::shape::{KeypointForm, Layout, Levels, MapShape};

use crate::common::{cmp32, passes, round32, values, wide32};
use crate::device::open;
use crate::mask_cases::{self, Case, FIXTURES};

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

fn grid_dims(case: &Case) -> MaskGridDims {
    MaskGridDims {
        batch: case.rows.len() / (case.k * (6 + case.nm)),
        k: case.k,
        nm: case.nm,
        proto_hw: case.proto_hw,
        input_hw: case.input_hw,
        row_stride: 6 + case.nm,
    }
}

/// The card's grids of a case's pairs.
fn card_grids(kernel: &MaskGrid, stream: &Arc<CudaStream>, case: &Case) -> Result<Vec<u8>, Error> {
    let protos = stream.clone_htod(&case.protos)?;
    let rows = stream.clone_htod(&case.rows)?;
    let mut words = stream.alloc_zeros::<u32>(2 * case.pairs.len())?;
    let mut grids = stream.alloc_zeros::<u8>(case.pairs.len() * MASK_GRID_BYTES)?;
    kernel.launch(
        stream,
        (&protos.as_view(), case.layout),
        &rows.as_view(),
        &case.pairs,
        (grid_dims(case), &mut words, &mut grids.as_view_mut()),
    )?;
    Ok(stream.clone_dtoh(&grids)?)
}

/// Random maps of 32 channels at a model's size and 300 rows an image, up to the last row of the last image,
/// with boxes inside, across and wholly outside the input. The map is padded to 36 channels a texel, so the
/// strides count.
fn full_size(proto_hw: (usize, usize), input_hw: (usize, usize), seed: u32) -> Case {
    let (batch, k, nm, pix) = (2usize, 300usize, 32usize, 36usize);
    let (mh, mw) = proto_hw;
    let (in_h, in_w) = (input_hw.0 as f32, input_hw.1 as f32);
    let protos = values(batch * mh * mw * pix, seed, -1.5, 1.5);
    let mut rows = values(batch * k * (6 + nm), seed + 2, -1.0, 1.0);
    let boxes = [
        // smaller than the grid: the prototypes are upsampled
        (0, 0, [100.3, 50.7, 131.9, 77.2]),
        (1, 299, [3.1, 2.2, in_w - 1.7, in_h - 0.9]),
        // wholly outside, past the far corner and before the near one
        (
            0,
            2,
            [in_w + 100.0, in_h + 80.0, in_w + 300.0, in_h + 200.0],
        ),
        (1, 1, [-500.5, -400.25, -120.5, -40.0]),
        (1, 0, [-40.5, 200.25, 90.5, in_h + 60.0]),
    ];
    for &(image, rank, bbox) in &boxes {
        rows[(image * k + rank) * (6 + nm)..][..4].copy_from_slice(&bbox);
    }
    Case {
        protos,
        layout: Layout {
            pix,
            img: mh * mw * pix,
        },
        proto_hw,
        nm,
        rows,
        k,
        input_hw,
        pairs: boxes
            .iter()
            .map(|&(image, rank, _)| (image, rank))
            .collect(),
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_mask_grid_is_the_reference_byte_for_byte() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let kernel = MaskGrid::load(&runtime)?;
    let mut cases = vec![
        ("disc", mask_cases::disc()),
        ("halfway disc", mask_cases::halfway()),
        ("box over the edge", mask_cases::over_the_edge()),
        ("empty and full", mask_cases::flat()),
        ("tie", mask_cases::tie()),
        ("channel order", mask_cases::channel_order()),
        ("tap order", mask_cases::tap_order()),
        ("160 x 160 map", full_size((160, 160), (640, 640), 701)),
        ("96 x 160 map", full_size((96, 160), (384, 640), 801)),
    ];
    cases.extend(FIXTURES.map(|name| (name, mask_cases::fixture(name).case)));
    let wide = |bytes: Vec<u8>| bytes.into_iter().map(f32::from).collect::<Vec<_>>();
    for (name, case) in &cases {
        let got = wide(card_grids(&kernel, stream, case)?);
        passes(
            "yolo_mask_grid_u8",
            name,
            &cmp32(&got, &wide(case.reference())),
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_mask_grid_queues_nothing_for_no_pair_and_refuses_what_does_not_fit() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let kernel = MaskGrid::load(&runtime)?;
    // one image of two rows
    let case = mask_cases::flat();
    let protos = stream.clone_htod(&case.protos)?;
    let rows = stream.clone_htod(&case.rows)?;
    let mut words = stream.alloc_zeros::<u32>(4)?;
    let untouched = vec![0xa5u8; MASK_GRID_BYTES];
    let mut grids = stream.clone_htod(&untouched)?;
    let mut launch = |pairs: &[(usize, usize)]| {
        kernel.launch(
            stream,
            (&protos.as_view(), case.layout),
            &rows.as_view(),
            pairs,
            (grid_dims(&case), &mut words, &mut grids.as_view_mut()),
        )
    };
    launch(&[])?;
    assert!(launch(&[(1, 0)]).is_err(), "an image past the batch");
    assert!(launch(&[(0, 2)]).is_err(), "a rank past the rows");
    assert!(
        launch(&[(0, 0), (0, 1)]).is_err(),
        "two grids into the bytes of one"
    );
    assert_eq!(stream.clone_dtoh(&grids)?, untouched);
    Ok(())
}
