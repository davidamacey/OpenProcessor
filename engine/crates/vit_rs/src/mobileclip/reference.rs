//! The converted image tower as a plain FP32 network, the oracle of the later lowering and kernels.
//!
//! Pixels of a map are rows of channels (`[h * w][c]`, the engine's NHWC); convolutions run through
//! the `gpu_nn` host references (`gpu_nn::reference::conv`, f64 accumulation), the blocks through
//! this crate's `reference::ops`. A depthwise convolution that doubles its channels (`PyTorch`
//! `groups = in_channels`, `out_channels = 2 * in_channels`) reads each input channel for `m`
//! consecutive output channels.

use gpu_nn::reference::conv::{ConvOperands, conv_first_u8, dwconv};
use gpu_nn::shape::{Activation, ConvShape, Layout};

use super::spec::{MciSpec, Mixer, out_side};
use crate::reference::ReferenceError;
use crate::reference::ops::{add, attention, gelu, l2_normalize, linear};
use crate::weights::{Checkpoint, LoadError};

/// A feature map: `h * w` pixels of `c` channels.
#[derive(Debug, Clone, PartialEq)]
struct Map {
    h: usize,
    w: usize,
    c: usize,
    data: Vec<f32>,
}

/// Every stage of one image's pass, by the converter's names (`stem`, `cpe3`, `stage0`, `down0`,
/// ..., `head_conv`), each `[h * w][c]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageStages {
    /// The stages in forward order.
    pub stages: Vec<(String, Vec<f32>)>,
    /// The head's mean over the pixels, `[head_width]`.
    pub pooled: Vec<f32>,
    /// The projection, `[output_dim]`.
    pub projected: Vec<f32>,
    /// The L2-normalised embedding, `[output_dim]`.
    pub embedding: Vec<f32>,
}

impl ImageStages {
    /// The stage `name`, if the tower has one.
    #[must_use]
    pub fn stage(&self, name: &str) -> Option<&[f32]> {
        self.stages
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_slice())
    }
}

fn to_f64(values: &[f32]) -> Vec<f64> {
    values.iter().map(|v| f64::from(*v)).collect()
}

fn to_f32(values: Vec<f64>) -> Vec<f32> {
    values.into_iter().map(|v| v as f32).collect()
}

/// `[oc][cin][ky][kx]` (`PyTorch`) as `[oc][ky][kx][cin]` (the dense kernel's layout).
fn dense_taps(w: &[f32], oc: usize, cin: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0; w.len()];
    for o in 0..oc {
        for c in 0..cin {
            for tap in 0..k * k {
                out[(o * k * k + tap) * cin + c] = f64::from(w[(o * cin + c) * k * k + tap]);
            }
        }
    }
    out
}

/// `[oc][1][ky][kx]` (`PyTorch`) as `[ky * k + kx][oc]` (the depthwise kernel's layout).
fn dw_taps(w: &[f32], oc: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0; w.len()];
    for o in 0..oc {
        for tap in 0..k * k {
            out[tap * oc + o] = f64::from(w[o * k * k + tap]);
        }
    }
    out
}

/// A depthwise convolution with `k / 2` padding of tensors `{name}.weight` and `{name}.bias`; the
/// weight's output channels are a whole multiple of the map's channels.
fn depthwise(
    map: &Map,
    ckpt: &Checkpoint,
    name: &str,
    k: usize,
    stride: usize,
) -> Result<Map, LoadError> {
    let (weight, bias) = (
        ckpt.get(&format!("{name}.weight"))?,
        ckpt.get(&format!("{name}.bias"))?,
    );
    let oc = bias.len();
    let mult = oc / map.c;
    // Output channel `o` reads input channel `o / mult`.
    let mut src = Vec::with_capacity(map.h * map.w * oc);
    for pixel in map.data.chunks(map.c) {
        for o in 0..oc {
            src.push(f64::from(pixel[o / mult]));
        }
    }
    let shape = ConvShape {
        batch: 1,
        h: map.h,
        w: map.w,
        c_in: oc,
        c_out: oc,
        k,
        stride,
        pad: k / 2,
    };
    let taps = dw_taps(weight, oc, k);
    let out = dwconv::<f64>(
        &shape,
        &ConvOperands {
            src: &src,
            src_layout: Layout::dense(map.h, map.w, oc),
            weight: &taps,
            wc: oc,
            bias: &to_f64(bias),
            act: Activation::None,
            residual: None,
        },
    );
    let (h, w) = (out_side(map.h, k, stride), out_side(map.w, k, stride));
    Ok(Map {
        h,
        w,
        c: oc,
        data: to_f32(out),
    })
}

/// A 1x1 convolution kept as a `[n][k]` matrix, over the pixels.
fn pointwise(map: &Map, ckpt: &Checkpoint, name: &str) -> Result<Map, LoadError> {
    let bias = ckpt.get(&format!("{name}.bias"))?;
    let data = linear(&map.data, map.c, ckpt.get(&format!("{name}.weight"))?, bias);
    Ok(Map {
        h: map.h,
        w: map.w,
        c: bias.len(),
        data,
    })
}

fn gelu_map(mut map: Map) -> Map {
    map.data = gelu(&map.data);
    map
}

/// The squeeze-excite gate: the mean over the pixels, two products with a `ReLU` between and a
/// sigmoid after, multiplied into every pixel.
fn squeeze_excite(map: Map, ckpt: &Checkpoint, prefix: &str) -> Result<Map, LoadError> {
    let pixels = (map.h * map.w) as f64;
    let mean: Vec<f32> = (0..map.c)
        .map(|c| (map.data.chunks(map.c).map(|p| f64::from(p[c])).sum::<f64>() / pixels) as f32)
        .collect();
    let hidden: Vec<f32> = linear(
        &mean,
        map.c,
        ckpt.get(&format!("{prefix}.reduce.weight"))?,
        ckpt.get(&format!("{prefix}.reduce.bias"))?,
    )
    .into_iter()
    .map(|v| v.max(0.0))
    .collect();
    let gate: Vec<f32> = linear(
        &hidden,
        hidden.len(),
        ckpt.get(&format!("{prefix}.expand.weight"))?,
        ckpt.get(&format!("{prefix}.expand.bias"))?,
    )
    .into_iter()
    .map(|v| (1.0 / (1.0 + (-f64::from(v)).exp())) as f32)
    .collect();
    let data = map
        .data
        .chunks(map.c)
        .flat_map(|p| p.iter().zip(&gate).map(|(v, g)| v * g))
        .collect();
    Ok(Map { data, ..map })
}

/// `x + fc2(gelu(fc1(dw7(x))))`: the conv-FFN with its residual.
fn ffn(map: &Map, ckpt: &Checkpoint, p: &str, spec: &MciSpec) -> Result<Map, LoadError> {
    let h = depthwise(map, ckpt, &format!("{p}.dw"), spec.ffn_kernel, 1)?;
    let h = gelu_map(pointwise(&h, ckpt, &format!("{p}.fc1"))?);
    let h = pointwise(&h, ckpt, &format!("{p}.fc2"))?;
    Ok(Map {
        h: map.h,
        w: map.w,
        c: map.c,
        data: add(&map.data, &h.data),
    })
}

/// `x + proj(attention(qkv(x)))` over the pixels as tokens.
fn attention_block(
    map: &Map,
    ckpt: &Checkpoint,
    p: &str,
    head_dim: usize,
) -> Result<Map, LoadError> {
    let c = map.c;
    let qkv = linear(
        &map.data,
        c,
        ckpt.get(&format!("{p}.qkv.weight"))?,
        ckpt.get(&format!("{p}.qkv.bias"))?,
    );
    let column = |from: usize| -> Vec<f32> {
        qkv.chunks(3 * c)
            .flat_map(|row| row[from..from + c].iter().copied())
            .collect()
    };
    let ctx = attention(
        (&column(0), &column(c), &column(2 * c)),
        c / head_dim,
        head_dim,
        (head_dim as f64).powf(-0.5),
    );
    let out = linear(
        &ctx,
        c,
        ckpt.get(&format!("{p}.proj.weight"))?,
        ckpt.get(&format!("{p}.proj.bias"))?,
    );
    Ok(Map {
        h: map.h,
        w: map.w,
        c: map.c,
        data: add(&map.data, &out),
    })
}

/// One image (planar `uint8`, `[3][size][size]`) through the tower.
///
/// # Errors
///
/// [`ReferenceError`] for an image of the wrong size or a tensor the checkpoint lacks.
pub fn forward(
    spec: &MciSpec,
    ckpt: &Checkpoint,
    image: &[u8],
) -> Result<ImageStages, ReferenceError> {
    let size = spec.size();
    if image.len() != 3 * size * size {
        return Err(ReferenceError::Image {
            hw: (size, size),
            want: 3 * size * size,
            got: image.len(),
        });
    }
    let mut stages: Vec<(String, Vec<f32>)> = Vec::new();
    let mut keep = |name: String, map: &Map| stages.push((name, map.data.clone()));
    let c0 = spec.embed_dims[0];
    let shape = ConvShape {
        batch: 1,
        h: size,
        w: size,
        c_in: 3,
        c_out: c0,
        k: 3,
        stride: 2,
        pad: 1,
    };
    let first = conv_first_u8::<f64>(
        &shape,
        image,
        &dense_taps(ckpt.get("stem.0.weight")?, c0, 3, 3),
        3,
        &to_f64(ckpt.get("stem.0.bias")?),
        Activation::None,
        false,
    );
    let side = out_side(size, 3, 2);
    let x = gelu_map(Map {
        h: side,
        w: side,
        c: c0,
        data: to_f32(first),
    });
    let x = gelu_map(depthwise(&x, ckpt, "stem.1", 3, 2)?);
    let mut x = gelu_map(pointwise(&x, ckpt, "stem.2")?);
    keep("stem".to_owned(), &x);
    for (i, mixer) in spec.mixers().into_iter().enumerate() {
        if spec.cpe_stages[i] {
            x = depthwise(&x, ckpt, &format!("cpe{i}"), spec.cpe_kernel, 1)?;
            keep(format!("cpe{i}"), &x);
        }
        for j in 0..spec.layers[i] {
            let p = format!("stages.{i}.{j}");
            x = match mixer {
                Mixer::RepMixer => {
                    depthwise(&x, ckpt, &format!("{p}.mixer"), spec.repmixer_kernel, 1)?
                }
                Mixer::Attention => attention_block(&x, ckpt, &p, spec.head_dim)?,
            };
            x = ffn(&x, ckpt, &p, spec)?;
        }
        keep(format!("stage{i}"), &x);
        if i + 1 < spec.layers.len() {
            let p = format!("downs.{i}");
            x = depthwise(
                &x,
                ckpt,
                &format!("{p}.dw"),
                spec.down_kernel,
                spec.down_stride,
            )?;
            if spec.se_downsamples[i + 1] {
                x = squeeze_excite(x, ckpt, &format!("{p}.se"))?;
            }
            x = gelu_map(pointwise(&gelu_map(x), ckpt, &format!("{p}.pw"))?);
            keep(format!("down{i}"), &x);
        }
    }
    let x = depthwise(&x, ckpt, "head.dw", spec.head_kernel, 1)?;
    let x = gelu_map(squeeze_excite(x, ckpt, "head.se")?);
    keep("head_conv".to_owned(), &x);
    let pixels = (x.h * x.w) as f64;
    let pooled: Vec<f32> = (0..x.c)
        .map(|c| (x.data.chunks(x.c).map(|p| f64::from(p[c])).sum::<f64>() / pixels) as f32)
        .collect();
    let proj = ckpt.get("head.proj")?;
    let out = spec.output_dim;
    let projected: Vec<f32> = (0..out)
        .map(|o| {
            pooled
                .iter()
                .enumerate()
                .map(|(c, v)| f64::from(*v) * f64::from(proj[c * out + o]))
                .sum::<f64>() as f32
        })
        .collect();
    let embedding = l2_normalize(&projected, 1e-12);
    Ok(ImageStages {
        stages,
        pooled,
        projected,
        embedding,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn checkpoint(entries: &[(&str, &[f32])]) -> Checkpoint {
        Checkpoint::from_tensors(
            entries
                .iter()
                .map(|(n, v)| ((*n).to_owned(), v.to_vec()))
                .collect::<BTreeMap<_, _>>(),
        )
    }

    #[test]
    fn a_depthwise_convolution_that_doubles_its_channels_reads_each_input_twice() {
        // One pixel of two channels [1, 10]; four 1x1 filters: outputs 0 and 1 read channel 0,
        // outputs 2 and 3 read channel 1 (`PyTorch` `groups = in_channels`).
        let ckpt = checkpoint(&[
            ("d.weight", &[2.0, 3.0, 5.0, 7.0]),
            ("d.bias", &[0.0, 0.0, 1.0, 0.0]),
        ]);
        let map = Map {
            h: 1,
            w: 1,
            c: 2,
            data: vec![1.0, 10.0],
        };
        let out = depthwise(&map, &ckpt, "d", 1, 1).expect("a convolution");
        assert_eq!((out.c, out.data), (4, vec![2.0, 3.0, 51.0, 70.0]));
    }

    #[test]
    fn a_strided_depthwise_convolution_halves_the_map() {
        let ckpt = checkpoint(&[
            ("d.weight", &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            ("d.bias", &[0.0]),
        ]);
        let data: Vec<f32> = (0..16).map(|v| v as f32).collect();
        let out = depthwise(
            &Map {
                h: 4,
                w: 4,
                c: 1,
                data,
            },
            &ckpt,
            "d",
            3,
            2,
        )
        .expect("conv");
        // The centre tap at stride 2 and padding 1 picks pixels (0,0), (0,2), (2,0), (2,2).
        assert_eq!((out.h, out.w, out.data), (2, 2, vec![0.0, 2.0, 8.0, 10.0]));
    }

    #[test]
    fn the_squeeze_excite_gate_scales_every_pixel_by_the_sigmoid_of_the_squeezed_mean() {
        // Two pixels of one channel [1, 3]: mean 2, reduce 2 - 1 = 1, ReLU 1, expand 1, sigmoid.
        let ckpt = checkpoint(&[
            ("s.reduce.weight", &[1.0]),
            ("s.reduce.bias", &[-1.0]),
            ("s.expand.weight", &[1.0]),
            ("s.expand.bias", &[0.0]),
        ]);
        let map = Map {
            h: 1,
            w: 2,
            c: 1,
            data: vec![1.0, 3.0],
        };
        let out = squeeze_excite(map, &ckpt, "s").expect("a gate");
        let gate = 0.731_058_6_f32;
        assert!((out.data[0] - gate).abs() < 1e-6 && (out.data[1] - 3.0 * gate).abs() < 1e-5);
        // A negative squeezed value is cut by the ReLU: gate = sigmoid(expand(0)) = 0.5.
        let ckpt = checkpoint(&[
            ("s.reduce.weight", &[1.0]),
            ("s.reduce.bias", &[-5.0]),
            ("s.expand.weight", &[4.0]),
            ("s.expand.bias", &[0.0]),
        ]);
        let map = Map {
            h: 1,
            w: 2,
            c: 1,
            data: vec![1.0, 3.0],
        };
        assert_eq!(
            squeeze_excite(map, &ckpt, "s").expect("a gate").data,
            vec![0.5, 1.5]
        );
    }
}
