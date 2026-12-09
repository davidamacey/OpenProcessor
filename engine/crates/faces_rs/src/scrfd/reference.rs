//! The detector's FP32 forward as `PyTorch` states it, from the checkpoint the converter wrote: the
//! oracle of the lowering. Every stage it passes through is kept, so a test can name the first one
//! that differs.

use super::heads::{Heads, Level};
use super::spec::{STRIDES, ScrfdSpec};
use crate::SpecError;
use crate::reference::{Map, add, avg_pool2, centred, conv, max_pool2, relu, sigmoid, upsample_to};
use crate::weights::{Checkpoint, LoadError};

/// What a forward pass produced.
#[derive(Debug, Clone, PartialEq)]
pub struct Forward {
    /// The map after the stem's pool.
    pub stem: Map,
    /// The output of every basic block, `layer<stage>.<block>`, in order.
    pub blocks: Vec<(String, Map)>,
    /// The three neck maps the head reads.
    pub neck: Vec<Map>,
    /// The raw heads.
    pub heads: Heads,
}

struct Net<'a> {
    ckpt: &'a Checkpoint,
}

impl Net<'_> {
    fn conv(
        &self,
        x: &Map,
        name: &str,
        oc: usize,
        geometry: (usize, usize, usize),
    ) -> Result<Map, LoadError> {
        Ok(conv(
            x,
            (
                self.ckpt.get(&format!("{name}.weight"))?,
                self.ckpt.get(&format!("{name}.bias"))?,
            ),
            oc,
            geometry,
        ))
    }
}

/// The forward pass over one image of planar `uint8` pixels `[3][h][w]`.
///
/// # Errors
///
/// [`SpecError::InputSize`] for sides that are not multiples of 32, [`LoadError`] for a tensor the
/// checkpoint lacks.
pub fn forward(
    spec: &ScrfdSpec,
    ckpt: &Checkpoint,
    image: &[u8],
    (h, w): (usize, usize),
) -> Result<Forward, ForwardError> {
    if h == 0 || w == 0 || !h.is_multiple_of(32) || !w.is_multiple_of(32) {
        return Err(SpecError::InputSize {
            height: h,
            width: w,
            multiple: 32,
        }
        .into());
    }
    let net = Net { ckpt };
    let (stem, blocks, outs) = net.backbone(spec, centred(image, h, w))?;
    let feats = net.neck(spec, &outs[1..])?;
    let levels = feats
        .iter()
        .enumerate()
        .map(|(level, f)| net.head(spec, level, f))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Forward {
        stem,
        blocks,
        neck: feats,
        heads: Heads { levels },
    })
}

/// The stem, the output of every block and of every stage.
type Backbone = (Map, Vec<(String, Map)>, Vec<Map>);

impl Net<'_> {
    fn backbone(&self, spec: &ScrfdSpec, image: Map) -> Result<Backbone, LoadError> {
        let mut x = image;
        for (i, oc) in spec.stem.iter().enumerate() {
            let stride = if i == 0 { 2 } else { 1 };
            x = relu(self.conv(&x, &format!("stem.{i}"), *oc, (3, stride, 1))?);
        }
        x = max_pool2(&x);
        let stem = x.clone();
        let (mut blocks, mut outs) = (Vec::new(), Vec::new());
        for (i, stage) in spec.stages.iter().enumerate() {
            for j in 0..stage.blocks {
                let name = format!("layer{}.{j}", i + 1);
                x = self.block(&name, &x, stage.planes, j == 0 && stage.stride == 2)?;
                blocks.push((name, x.clone()));
            }
            outs.push(x.clone());
        }
        Ok((stem, blocks, outs))
    }

    /// `relu(conv2(relu(conv1(x))) + shortcut(x))`, the shortcut a pooled 1 x 1 convolution when the
    /// block downsamples.
    fn block(&self, name: &str, x: &Map, planes: usize, down: bool) -> Result<Map, LoadError> {
        let stride = if down { 2 } else { 1 };
        let a = relu(self.conv(x, &format!("{name}.conv1"), planes, (3, stride, 1))?);
        let b = self.conv(&a, &format!("{name}.conv2"), planes, (3, 1, 1))?;
        let short = if down {
            self.conv(
                &avg_pool2(x),
                &format!("{name}.shortcut"),
                planes,
                (1, 1, 0),
            )?
        } else {
            x.clone()
        };
        Ok(relu(add(b, &short)))
    }

    /// The PAFPN over the last three stage outputs.
    fn neck(&self, spec: &ScrfdSpec, ins: &[Map]) -> Result<Vec<Map>, LoadError> {
        let c = spec.neck.channels;
        let lat = ins
            .iter()
            .enumerate()
            .map(|(i, m)| self.conv(m, &format!("neck.lateral.{i}"), c, (1, 1, 0)))
            .collect::<Result<Vec<_>, _>>()?;
        let mid = add(lat[1].clone(), &upsample_to(&lat[2], (lat[1].h, lat[1].w)));
        let top = add(lat[0].clone(), &upsample_to(&mid, (lat[0].h, lat[0].w)));
        let fpn = [
            self.conv(&top, "neck.fpn.0", c, (3, 1, 1))?,
            self.conv(&mid, "neck.fpn.1", c, (3, 1, 1))?,
            self.conv(&lat[2], "neck.fpn.2", c, (3, 1, 1))?,
        ];
        let p1 = add(
            fpn[1].clone(),
            &self.conv(&fpn[0], "neck.down.0", c, (3, 2, 1))?,
        );
        let p2 = add(
            fpn[2].clone(),
            &self.conv(&p1, "neck.down.1", c, (3, 2, 1))?,
        );
        Ok(vec![
            fpn[0].clone(),
            self.conv(&p1, "neck.pafpn.0", c, (3, 1, 1))?,
            self.conv(&p2, "neck.pafpn.1", c, (3, 1, 1))?,
        ])
    }

    /// One level of the head: the shared tower, then the class, box and keypoint convolutions, each
    /// read as `[cell][anchor * width]` (anchors are ordered row, column, anchor of the cell).
    fn head(&self, spec: &ScrfdSpec, level: usize, f: &Map) -> Result<Level, LoadError> {
        let a = spec.head.anchors;
        let mut t = f.clone();
        for i in 0..spec.head.tower {
            let name = format!("head.{level}.tower.{i}");
            t = relu(self.conv(&t, &name, spec.head.feat, (3, 1, 1))?);
        }
        let branch = |name: &str, width: usize| -> Result<Map, LoadError> {
            self.conv(&t, &format!("head.{level}.{name}"), width * a, (3, 1, 1))
        };
        let per_cell = |m: &Map| -> Vec<f32> {
            let mut out = Vec::with_capacity(m.data.len());
            for p in 0..m.h * m.w {
                out.extend((0..m.c).map(|ch| m.data[ch * m.h * m.w + p]));
            }
            out
        };
        Ok(Level {
            stride: STRIDES[level],
            scores: per_cell(&sigmoid(branch("cls", 1)?)),
            boxes: per_cell(&branch("reg", 4)?),
            points: per_cell(&branch("kps", 10)?),
        })
    }
}

/// Why the reference forward did not run.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ForwardError {
    /// The input size is not one the network takes.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// A tensor the forward reads is not in the checkpoint.
    #[error(transparent)]
    Load(#[from] LoadError),
}
