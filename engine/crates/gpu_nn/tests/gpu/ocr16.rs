//! The `ocr16` area on a real device: the FP16 pooling window, global average pool and gate
//! product, each against the f64 oracle on the same FP16 values under the kernel's row of
//! `engine/kernels/tolerances.toml`, over strided views. The cases are those of the host tests
//! `numerics_ocr16.rs`. Pending the area's build, as `main.rs` says.

use cudakit::Error;
use gpu_nn::kernels::convmma::Operand;
use gpu_nn::kernels::ocr16::Ocr16;
use gpu_nn::reference::clip::scale_channels;
use gpu_nn::reference::conv::window;
use gpu_nn::reference::yolo::avgpool;
use gpu_nn::shape::{Layout, MapShape, WindowMode, WindowShape};
use half::f16;

use crate::common::{cmp16, halves, passes, round16, values, wide};
use crate::device::open;

fn bits(v: &[f16]) -> Vec<u16> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn from_bits(v: &[u16]) -> Vec<f16> {
    v.iter().map(|x| f16::from_bits(*x)).collect()
}

/// `values` laid out in a wider buffer: `pad` extra channels per pixel, the view at channel 0.
fn strided(dense: &[f16], pixels: usize, c: usize, pad: usize) -> Vec<f16> {
    let mut out = vec![f16::ZERO; pixels * (c + pad)];
    for p in 0..pixels {
        out[p * (c + pad)..p * (c + pad) + c].copy_from_slice(&dense[p * c..(p + 1) * c]);
    }
    out
}

fn unstride(wide_buffer: &[f16], pixels: usize, c: usize, pad: usize) -> Vec<f16> {
    (0..pixels)
        .flat_map(|p| {
            wide_buffer[p * (c + pad)..p * (c + pad) + c]
                .iter()
                .copied()
        })
        .collect()
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_window_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let rt = open()?;
    let k = Ocr16::load(&rt)?;
    let stream = rt.stream();
    let base = WindowShape {
        batch: 2,
        h: 12,
        w: 17,
        c: 24,
        window: (2, 2),
        stride: (1, 1),
        pad_end: (1, 1),
    };
    let cases = [
        (base, WindowMode::Max, "2 x 2 maximum padded at the end"),
        (
            WindowShape {
                h: 3,
                w: 40,
                window: (3, 2),
                stride: (3, 2),
                pad_end: (0, 0),
                ..base
            },
            WindowMode::Mean,
            "3 x 2 mean",
        ),
        (
            WindowShape {
                window: (1, 1),
                stride: (2, 1),
                pad_end: (0, 0),
                ..base
            },
            WindowMode::Max,
            "a pick at stride (2, 1)",
        ),
    ];
    for (shape, mode, case) in cases {
        let (oh, ow) = shape.out_size().expect("a window");
        let dense_layout = Layout::dense(shape.h, shape.w, shape.c);
        let x = halves(&values(
            shape.batch * shape.h * shape.w * shape.c,
            301,
            -9.0,
            9.0,
        ));
        // The input and the output are views of buffers with 8 extra channels per pixel.
        let pad = 8;
        let src_layout = Layout {
            pix: shape.c + pad,
            img: shape.h * shape.w * (shape.c + pad),
        };
        let dst_layout = Layout {
            pix: shape.c + pad,
            img: oh * ow * (shape.c + pad),
        };
        let wide_x = strided(&x, shape.batch * shape.h * shape.w, shape.c, pad);
        let dsrc = stream.clone_htod(&bits(&wide_x))?;
        let mut ddst = stream.alloc_zeros::<u16>(shape.batch * dst_layout.img)?;
        k.window(
            stream,
            (&shape, mode),
            Operand {
                data: &dsrc.as_view(),
                layout: src_layout,
            },
            (&mut ddst.as_view_mut(), dst_layout),
        )?;
        let got = unstride(
            &from_bits(&stream.clone_dtoh(&ddst)?),
            shape.batch * oh * ow,
            shape.c,
            pad,
        );
        let want = round16(window(&shape, mode, &wide(&x), dense_layout).into_iter());
        passes("ocr16_window_f16", case, &cmp16(&got, &want));
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_global_pool_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let rt = open()?;
    let k = Ocr16::load(&rt)?;
    let stream = rt.stream();
    // 40 channels (one tile and a part), 400 pixels (two groups), a 5-pixel map and a 1-pixel map.
    for (batch, h, w, c) in [(2, 20, 20, 40), (3, 1, 5, 24), (2, 1, 1, 64)] {
        let shape = MapShape { batch, h, w, c };
        let layout = Layout::dense(h, w, c);
        let x = halves(&values(batch * h * w * c, 311, -3.0, 3.0));
        let dsrc = stream.clone_htod(&bits(&x))?;
        let mut ddst = stream.alloc_zeros::<u16>(batch * c)?;
        k.gpool(
            stream,
            &shape,
            Operand {
                data: &dsrc.as_view(),
                layout,
            },
            (&mut ddst.as_view_mut(), Layout::dense(1, 1, c)),
        )?;
        let got = from_bits(&stream.clone_dtoh(&ddst)?);
        let want = round16(avgpool(&shape, &wide(&x), layout).into_iter());
        passes(
            "ocr16_gpool_f16",
            &format!("{batch} x {h} x {w} x {c}"),
            &cmp16(&got, &want),
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_gate_product_matches_the_oracle_on_the_device() -> Result<(), Error> {
    let rt = open()?;
    let k = Ocr16::load(&rt)?;
    let stream = rt.stream();
    let shape = MapShape {
        batch: 2,
        h: 7,
        w: 9,
        c: 40,
    };
    let dense = Layout::dense(7, 9, 40);
    let layout = Layout {
        pix: 48,
        img: 63 * 48,
    };
    let gate_layout = Layout::dense(1, 1, 40);
    let x = halves(&values(2 * 63 * 40, 321, -3.0, 3.0));
    let gate = halves(&values(80, 322, 0.0, 1.0));
    let wide_x = strided(&x, 2 * 63, 40, 8);
    let mut dx = stream.clone_htod(&bits(&wide_x))?;
    let dgate = stream.clone_htod(&bits(&gate))?;
    k.scale(
        stream,
        &shape,
        (&mut dx.as_view_mut(), layout),
        (&dgate.as_view(), gate_layout),
    )?;
    let got = unstride(&from_bits(&stream.clone_dtoh(&dx)?), 2 * 63, 40, 8);
    let want = round16(
        scale_channels(&shape, (&wide(&x), dense), (&wide(&gate), gate_layout)).into_iter(),
    );
    passes("ocr16_scale_f16", "2 x 7 x 9 x 40", &cmp16(&got, &want));
    Ok(())
}
