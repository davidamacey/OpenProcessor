//! The `obb` area and the pooling of the classification head on a real device: each kernel against
//! the f64 oracle under its row of `engine/kernels/tolerances.toml` (the device's figure, which sets
//! the provisional limits for good; the decode's sine and cosine are libdevice's here), and against
//! the host emulation (printed).
//!
//! Pending wave run: needs `--features kernels`, the `yolo`, `norm` and `obb` areas built in the pinned
//! builder image and `CUDAKIT_REQUIRE_GPU=1`.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- obb`

use cudakit::Error;
use gpu_nn::kernels::conv::Operand;
use gpu_nn::kernels::norm::{Norm, TopkSizes};
use gpu_nn::kernels::obb::{Dims, Obb};
use gpu_nn::kernels::yolo::{Target, Yolo};
use gpu_nn::reference::obb::{decode, rows_nms, suppress};
use gpu_nn::reference::select::topk;
use gpu_nn::reference::yolo::avgpool;
use gpu_nn::shape::{AngleForm, Layout, Levels, MapShape, Suppress};

use crate::common::{cmp32, passes, round32, values, wide32};
use crate::device::open;

const ANCHORS: usize = 84;
const BATCH: usize = 2;

fn levels() -> Levels {
    Levels {
        widths: [8, 4, 2],
        offsets: [0, 64, 80],
        strides: [8.0, 16.0, 32.0],
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_global_average_pool_matches_the_oracle() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let shape = MapShape {
        batch: BATCH,
        h: 20,
        w: 20,
        c: 40,
    };
    let src = values(BATCH * 400 * 40, 501, -3.0, 3.0);
    let layout = Layout::dense(20, 20, 40);
    let device = stream.clone_htod(&src)?;
    let mut out = stream.alloc_zeros::<f32>(BATCH * 40)?;
    Yolo::load(&runtime)?.avgpool(
        stream,
        &shape,
        Operand {
            data: &device.as_view(),
            layout,
        },
        Target {
            data: &mut out.as_view_mut(),
            layout: Layout { pix: 40, img: 40 },
        },
    )?;
    let got = stream.clone_dtoh(&out)?;
    let want = round32(avgpool(&shape, &wide32(&src), layout).into_iter());
    passes("yolo_avgpool_f32", "2 x 20 x 20 x 40", &cmp32(&got, &want));
    eprintln!(
        "yolo_avgpool_f32 device against emulation: {:?}",
        cmp32(&got, &avgpool(&shape, &src, layout))
    );
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_decode_matches_the_oracle_in_both_angle_forms() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let kernels = Obb::load(&runtime)?;
    let dims = dims();
    for form in [AngleForm::SigmoidShifted, AngleForm::Raw] {
        let dist = values(BATCH * ANCHORS * 4, 511, 0.2, 6.0);
        let angle = values(BATCH * ANCHORS, 512, -3.0, 3.0);
        let (d_dist, d_angle) = (stream.clone_htod(&dist)?, stream.clone_htod(&angle)?);
        let mut out = stream.alloc_zeros::<f32>(BATCH * ANCHORS * 5)?;
        kernels.decode(
            stream,
            (&d_dist.as_view(), &d_angle.as_view()),
            (dims, levels(), form),
            &mut out.as_view_mut(),
        )?;
        let got = stream.clone_dtoh(&out)?;
        let want = round32(
            decode(
                (&wide32(&dist), &wide32(&angle)),
                (BATCH, ANCHORS),
                &levels(),
                form,
            )
            .into_iter(),
        );
        passes("obb_decode_f32", &format!("{form:?}"), &cmp32(&got, &want));
    }
    Ok(())
}

fn dims() -> Dims {
    Dims {
        batch: BATCH,
        anchors: ANCHORS,
        nc: 3,
        k: ANCHORS,
    }
}

/// The suppression and the rows over crowded boxes, from the host's arg-max so the kernel is judged
/// alone; the keep decisions are exact against the oracle.
#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_suppression_and_the_rows_match_the_oracle() -> Result<(), Error> {
    let runtime = open()?;
    let stream = runtime.stream();
    let kernels = Obb::load(&runtime)?;
    let norm = Norm::load(&runtime)?;
    let dims = dims();
    let n = BATCH * ANCHORS;
    let xy = values(n * 2, 521, 0.0, 14.0);
    let wh = values(n * 2, 522, 4.0, 20.0);
    let theta = values(n, 523, -0.8, 2.4);
    let boxes: Vec<f32> = (0..n)
        .flat_map(|i| [xy[2 * i], xy[2 * i + 1], wh[2 * i], wh[2 * i + 1], theta[i]])
        .collect();
    let scores = values(n * 3, 524, 0.0, 0.9);
    let best_of = topk(&scores, 3, 1);
    let best: Vec<f32> = best_of.iter().map(|(_, v)| *v).collect();
    let class: Vec<u32> = best_of.iter().map(|(i, _)| *i).collect();
    let rule = Suppress {
        conf: 0.25,
        iou: 0.7,
        agnostic: false,
    };
    let (d_boxes, d_best, d_class) = (
        stream.clone_htod(&boxes)?,
        stream.clone_htod(&best)?,
        stream.clone_htod(&class)?,
    );
    let mut masked = stream.alloc_zeros::<f32>(n)?;
    kernels.suppress(
        stream,
        (&d_boxes.as_view(), &d_best.as_view(), &d_class.as_view()),
        (dims, rule),
        &mut masked.as_view_mut(),
    )?;
    let got = stream.clone_dtoh(&masked)?;
    let want = suppress(
        (&wide32(&boxes), &wide32(&best), &class),
        (BATCH, ANCHORS),
        &rule,
    );
    passes(
        "obb_suppress_f32",
        "crowded boxes, class-aware",
        &cmp32(&got, &round32(want.into_iter())),
    );
    // The top-k over the survivors (the norm area's) and the rows.
    let sizes = TopkSizes::new(BATCH, ANCHORS, ANCHORS).map_err(|e| Error::Unsupported {
        context: "obb test",
        reason: e.to_string(),
    })?;
    let mut partial = stream.alloc_zeros::<u64>(sizes.partial)?;
    let mut sel = stream.alloc_zeros::<u32>(sizes.out)?;
    norm.topk(
        stream,
        &masked.as_view(),
        ANCHORS,
        ANCHORS,
        &mut partial.as_view_mut(),
        &mut sel.as_view_mut(),
    )?;
    let mut rows = stream.alloc_zeros::<f32>(BATCH * ANCHORS * 7)?;
    kernels.rows_nms(
        stream,
        (&d_boxes.as_view(), &d_class.as_view(), &sel.as_view()),
        dims,
        &mut rows.as_view_mut(),
    )?;
    let got = stream.clone_dtoh(&rows)?;
    let ranked: Vec<Vec<(u32, f32)>> = stream
        .clone_dtoh(&masked)?
        .chunks(ANCHORS)
        .map(|image| topk(image, ANCHORS, ANCHORS))
        .collect();
    passes(
        "obb_rows_nms_f32",
        "survivors and padding",
        &cmp32(&got, &rows_nms((&boxes, &class), ANCHORS, &ranked)),
    );
    Ok(())
}
