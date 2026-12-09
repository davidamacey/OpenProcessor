//! The detector's forward: body, feature pyramid, large-kernel neck, branch stacks and the two
//! transposed convolutions.

use super::ops::{Chw, concat, conv_transpose2, relu, sigmoid, up};
use super::{Geometry, Stages, body, dense, layer_conv, put};
use crate::spec::{DetSpec, LEVELS};
use crate::weights::{Checkpoint, LoadError};

fn large(
    ckpt: &Checkpoint,
    name: &str,
    x: &Chw,
    (c, width, k): (usize, usize, usize),
) -> Result<Chw, LoadError> {
    let dw = layer_conv(
        ckpt,
        &format!("{name}.dw"),
        x,
        Geometry {
            oc: c,
            kernel: (k, k),
            stride: (1, 1),
            pads: [k / 2; 4],
            depthwise: true,
        },
        true,
    )?;
    layer_conv(ckpt, &format!("{name}.pw"), &dw, dense(width, 1, 1), true)
}

/// The detector's stages for one image of `uint8` planes `[3][h][w]` already normalised in `x`;
/// `stages["map"]` is the probability map `[1][h][w]`.
///
/// # Errors
///
/// [`LoadError::Tensor`] for a tensor the architecture needs that the checkpoint lacks.
pub fn det_forward(spec: &DetSpec, ckpt: &Checkpoint, x: &Chw) -> Result<Stages, LoadError> {
    let mut stages = Stages::new();
    let outs = body(ckpt, (spec.stem, spec.pre, &spec.blocks), x, &mut stages)?;
    let n = &spec.neck;
    let feats: Vec<&Chw> = spec.taps.iter().map(|&i| &outs[i]).collect();
    let mut ins = Vec::with_capacity(LEVELS);
    for (t, f) in feats.iter().enumerate() {
        ins.push(layer_conv(
            ckpt,
            &format!("neck.in{t}"),
            f,
            dense(n.inner, 1, 1),
            false,
        )?);
    }
    let mut p = vec![ins[LEVELS - 1].clone()];
    for t in (0..LEVELS - 1).rev() {
        p.insert(0, ins[t].plus(&up(&p[0], 2)));
        put(&mut stages, &format!("fpn{t}"), &p[0]);
    }
    let mut q = Vec::with_capacity(LEVELS);
    for (t, pt) in p.iter().enumerate() {
        let y = large(ckpt, &format!("neck.lk{t}"), pt, (n.inner, n.width, n.lk))?;
        put(&mut stages, &format!("lk{t}"), &y);
        q.push(y);
    }
    let mut r = vec![q[0].clone()];
    for t in 0..LEVELS - 1 {
        let down = layer_conv(
            ckpt,
            &format!("neck.down{t}"),
            &r[t],
            dense(n.width, 3, 2),
            false,
        )?;
        r.push(q[t + 1].plus(&down));
        put(&mut stages, &format!("bottom{}", t + 1), &r[t + 1]);
    }
    let mut a = Vec::with_capacity(LEVELS);
    for (t, rt) in r.iter().enumerate() {
        let s = large(
            ckpt,
            &format!("neck.refine{t}"),
            rt,
            (n.width, n.width, n.lk),
        )?;
        put(&mut stages, &format!("refine{t}"), &s);
        let mut y = layer_conv(
            ckpt,
            &format!("neck.asf{t}.reduce"),
            &s,
            dense(n.mid, 1, 1),
            true,
        )?;
        for k in &n.ks {
            y = layer_conv(
                ckpt,
                &format!("neck.asf{t}.k{k}"),
                &y,
                dense(n.mid, *k, 1),
                true,
            )?;
        }
        let e = relu(&layer_conv(
            ckpt,
            &format!("neck.asf{t}.expand"),
            &y,
            dense(n.width, 1, 1),
            true,
        )?);
        a.push(s.plus(&e));
        put(&mut stages, &format!("asf{t}"), &a[t]);
    }
    let joined = concat(&[&up(&a[3], 8), &up(&a[2], 4), &up(&a[1], 2), &a[0]]);
    put(&mut stages, "joined", &joined);
    let h = relu(&layer_conv(
        ckpt,
        "head.conv",
        &joined,
        dense(n.width, 3, 1),
        true,
    )?);
    let h = relu(&transposed(ckpt, "head.up1", &h, n.width)?);
    let h = transposed(ckpt, "head.up2", &h, 1)?;
    put(&mut stages, "map", &sigmoid(&h));
    Ok(stages)
}

fn transposed(ckpt: &Checkpoint, name: &str, x: &Chw, oc: usize) -> Result<Chw, LoadError> {
    Ok(conv_transpose2(
        x,
        ckpt.get(&format!("{name}.weight"))?,
        ckpt.get(&format!("{name}.bias"))?,
        oc,
    ))
}
