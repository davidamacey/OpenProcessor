//! The launches of the FP16 ops ([`super::Op::ConvMma`] and its siblings): the `convmma` area's
//! launchers on the FP16 spans of the arena, the FP16 and FP32 weight views of the pass and the
//! pass's overflow word.

use cudakit::cudarc::driver::{CudaSlice, CudaView};

use super::face_ops::PreluOp;
use super::fused_ops::{DwPairOp, SeGateOp};
use super::lower::{AttnOp, ConvOp, FirstOp, MaxBlurOp, PoolOp};
use super::lower16::{CastOp, ConvMmaOp, ConvT2MmaOp};
use super::run::{CudaRunError, Runner};
use super::views::Table;
use crate::kernels::NnRuntime;
use crate::kernels::convmma::{ConvArgs, ConvMma, GateConv, Geometry, Operand, SeGateArgs};
use crate::kernels::convmma_layers::{DwArgs, DwPairArgs, Layers, Pointwise};
use crate::net::fp16::Format;
use crate::shape::{Activation, ConvT2Products, MapShape};

/// The `convmma` area's launchers, loaded for one device.
#[derive(Debug)]
pub(super) struct Fp16Kernels {
    conv: ConvMma,
    layers: Layers,
}

impl Fp16Kernels {
    pub(super) fn load(runtime: &NnRuntime) -> Result<Self, cudakit::Error> {
        Ok(Self {
            conv: ConvMma::load(runtime)?,
            layers: Layers::load(runtime)?,
        })
    }
}

/// What one pass gives every FP16 launch: the runner, the weights in both formats and the input
/// planes.
pub(super) struct Pass<'a> {
    pub(super) runner: &'a Runner,
    pub(super) wide: &'a [CudaView<'a, f32>],
    pub(super) halves: &'a [CudaView<'a, u16>],
    pub(super) input: &'a CudaView<'a, u8>,
}

fn wrong(what: &str) -> CudaRunError {
    CudaRunError::Operands(format!("{what} names one span twice"))
}

impl Pass<'_> {
    fn kernels(&self) -> Result<&Fp16Kernels, CudaRunError> {
        self.runner.convmma()
    }

    pub(super) fn first(&self, table: &mut Table, f: &FirstOp) -> Result<(), CudaRunError> {
        let mut dst = table.u16_write[f.dst.slot].view_mut();
        self.kernels()?.layers.first_u8(
            self.runner.stream(),
            &f.shape,
            self.input,
            (
                &self.halves[f.weight.0 as usize],
                f.wc,
                &self.wide[f.bias.0 as usize],
            ),
            (f.act, f.centred),
            (&mut dst, f.dst.layout),
        )?;
        Ok(())
    }

    pub(super) fn conv(&self, table: &mut Table, c: &ConvMmaOp) -> Result<(), CudaRunError> {
        let src = table.u16_read[c.src.slot].view();
        let residual = c
            .residual
            .map(|r| (table.u16_read[r.slot].view(), r.layout));
        let args = ConvArgs {
            geometry: Geometry {
                shape: c.shape,
                wc: c.wc,
                w_stride: c.shape.k * c.shape.k * c.wc,
                src_z: 0,
                w_z: 0,
                dst_z: 0,
                groups: 1,
            },
            src: Operand {
                data: &src,
                layout: c.src.layout,
            },
            weight: &self.halves[c.weight.0 as usize],
            bias: &self.wide[c.bias.0 as usize],
            act: c.act,
            alpha: 1.0,
            residual: residual.as_ref().map(|(data, layout)| Operand {
                data,
                layout: *layout,
            }),
            slope: c.slope.map(|slope| &self.wide[slope.0 as usize]),
        };
        let mut dst = table.u16_write[c.dst.slot].view_mut();
        self.kernels()?.conv.conv(
            self.runner.stream(),
            c.tile,
            &args,
            (&mut dst, c.dst.layout),
        )?;
        Ok(())
    }

    /// The launches of a transposed convolution ([`ConvT2Products`]): each from its own first
    /// weight and first output element, over the same input and bias.
    pub(super) fn conv_t2(&self, table: &mut Table, c: &ConvT2MmaOp) -> Result<(), CudaRunError> {
        let products = &c.products;
        let short =
            || CudaRunError::Operands("a transposed convolution's operands are short".into());
        let src = table.u16_read[c.src].view();
        let mut dst = table.u16_write[c.dst].view_mut();
        for launch in 0..ConvT2Products::LAUNCHES {
            let weight = self.halves[c.weight.0 as usize]
                .try_slice(products.weight_start(launch)..)
                .ok_or_else(short)?;
            let args = ConvArgs {
                geometry: Geometry {
                    shape: products.shape,
                    wc: products.wc,
                    w_stride: products.wc,
                    src_z: 0,
                    w_z: products.w_z,
                    dst_z: products.dst_z,
                    groups: ConvT2Products::GROUPS,
                },
                src: Operand {
                    data: &src,
                    layout: products.src,
                },
                weight: &weight,
                bias: &self.wide[c.bias.0 as usize],
                act: Activation::None,
                alpha: 1.0,
                residual: None,
                slope: None,
            };
            let mut rows = dst
                .try_slice_mut(products.dst_start(launch)..)
                .ok_or_else(short)?;
            self.kernels()?.conv.conv(
                self.runner.stream(),
                c.tile,
                &args,
                (&mut rows, products.dst),
            )?;
        }
        Ok(())
    }

    pub(super) fn depthwise(&self, table: &mut Table, c: &ConvOp) -> Result<(), CudaRunError> {
        let src = table.u16_read[c.src.slot].view();
        let residual = c
            .residual
            .map(|r| (table.u16_read[r.slot].view(), r.layout));
        let args = DwArgs {
            shape: c.shape,
            src: Operand {
                data: &src,
                layout: c.src.layout,
            },
            weight: &self.wide[c.weight.0 as usize],
            wc: c.wc,
            bias: &self.wide[c.bias.0 as usize],
            act: c.act,
            residual: residual.as_ref().map(|(data, layout)| Operand {
                data,
                layout: *layout,
            }),
        };
        let mut dst = table.u16_write[c.dst.slot].view_mut();
        self.kernels()?
            .layers
            .depthwise(self.runner.stream(), &args, (&mut dst, c.dst.layout))?;
        Ok(())
    }

    pub(super) fn pool(&self, table: &mut Table, p: &PoolOp) -> Result<(), CudaRunError> {
        let src = table.u16_read[p.src.slot].view();
        let mut dst = table.u16_write[p.dst.slot].view_mut();
        let from = Operand {
            data: &src,
            layout: p.src.layout,
        };
        let layers = &self.kernels()?.layers;
        let to = (&mut dst, p.dst.layout);
        if p.upsample {
            layers.upsample2(self.runner.stream(), &p.shape, from, to)?;
        } else {
            layers.maxpool5(self.runner.stream(), &p.shape, from, to)?;
        }
        Ok(())
    }

    pub(super) fn max_blur(&self, table: &mut Table, m: &MaxBlurOp) -> Result<(), CudaRunError> {
        let src = table.u16_read[m.src.slot].view();
        let mut dst = table.u16_write[m.dst.slot].view_mut();
        self.kernels()?.layers.max_blur(
            self.runner.stream(),
            &m.shape,
            Operand {
                data: &src,
                layout: m.src.layout,
            },
            &self.wide[m.weight.0 as usize],
            (&mut dst, m.dst.layout),
        )?;
        Ok(())
    }

    pub(super) fn prelu(&self, table: &mut Table, p: &PreluOp) -> Result<(), CudaRunError> {
        let mut x = table.u16_write[p.x.slot].view_mut();
        self.kernels()?.layers.prelu(
            self.runner.stream(),
            &p.shape,
            (&mut x, p.x.layout),
            &self.wide[p.slope.0 as usize],
        )?;
        Ok(())
    }

    pub(super) fn dw_pair(&self, table: &mut Table, p: &DwPairOp) -> Result<(), CudaRunError> {
        let src = table.u16_read[p.src.slot].view();
        let mut dst = table.u16_write[p.dst.slot].view_mut();
        let stage = |s: &super::fused_ops::PointwiseOp| Pointwise {
            weight: &self.wide[s.weight.0 as usize],
            bias: &self.wide[s.bias.0 as usize],
            act: s.act,
        };
        self.kernels()?.layers.dw_pair(
            self.runner.stream(),
            &DwPairArgs {
                shape: p.shape,
                src: Operand {
                    data: &src,
                    layout: p.src.layout,
                },
                first: stage(&p.first),
                second: stage(&p.second),
            },
            (&mut dst, p.dst.layout),
        )?;
        Ok(())
    }

    pub(super) fn se_gate(&self, table: &mut Table, g: &SeGateOp) -> Result<(), CudaRunError> {
        let src = table.u16_read[g.src.slot].view();
        let mut gate = table.u16_write[g.gate.slot].view_mut();
        let conv = |c: &super::fused_ops::GateConvOp| GateConv {
            weight: &self.halves[c.weight.0 as usize],
            wc: c.wc,
            bias: &self.wide[c.bias.0 as usize],
        };
        self.kernels()?.conv.se_gate(
            self.runner.stream(),
            &SeGateArgs {
                shape: g.shape,
                src: Operand {
                    data: &src,
                    layout: g.src.layout,
                },
                squeeze: conv(&g.squeeze),
                se: g.se,
                excite: conv(&g.excite),
            },
            (&mut gate, g.gate.layout),
        )?;
        Ok(())
    }

    pub(super) fn attn_flash(&self, table: &mut Table, a: &AttnOp) -> Result<(), CudaRunError> {
        let qkv = table.u16_read[a.qkv.slot].view();
        let [ctx, v] = table
            .u16_write
            .get_disjoint_mut([a.ctx.slot, a.v.slot])
            .map_err(|_| wrong("the fused attention"))?;
        let (mut ctx_view, mut v_view) = (ctx.view_mut(), v.view_mut());
        self.kernels()?.conv.attn_flash(
            self.runner.stream(),
            &a.shape,
            Operand {
                data: &qkv,
                layout: a.qkv.layout,
            },
            (&mut ctx_view, a.ctx.layout),
            (&mut v_view, a.v.layout),
        )?;
        Ok(())
    }

    /// One launch per image, each on that image's slices and with its own word of `flag`: the
    /// words tell which images overflowed, so a video's rows never depend on its batch-mates.
    pub(super) fn cast(
        &self,
        table: &mut Table,
        c: &CastOp,
        flag: Option<&mut CudaSlice<u32>>,
    ) -> Result<(), CudaRunError> {
        let flag =
            flag.ok_or_else(|| CudaRunError::Operands("a cast without a flag word".into()))?;
        let layers = &self.kernels()?.layers;
        let stream = self.runner.stream();
        let one = MapShape {
            batch: 1,
            ..c.shape
        };
        for image in 0..c.shape.batch {
            let mut word = flag.slice_mut(image..=image);
            match c.to {
                Format::F32 => {
                    let src = table.u16_read[c.src.slot].view();
                    let mut dst = table.f32_write[c.dst.slot].view_mut();
                    layers.cast_to_f32(
                        stream,
                        &one,
                        Operand {
                            data: &src.slice(image * c.src.layout.img..),
                            layout: c.src.layout,
                        },
                        (&mut dst.slice_mut(image * c.dst.layout.img..), c.dst.layout),
                        &mut word,
                    )?;
                }
                Format::F16 => {
                    let src = table.f32_read[c.src.slot].view();
                    let mut dst = table.u16_write[c.dst.slot].view_mut();
                    layers.cast_to_f16(
                        stream,
                        &one,
                        (&src.slice(image * c.src.layout.img..), c.src.layout),
                        (&mut dst.slice_mut(image * c.dst.layout.img..), c.dst.layout),
                        &mut word,
                    )?;
                }
            }
        }
        Ok(())
    }
}
