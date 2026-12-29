//! What an [`Op`] needs of the runner and which kernels it launches: the areas to load and the
//! `(area, entry point)` list `tests/kernel_abi.rs` holds to the device source. Split from
//! [`super::lower`], which makes the ops.

use super::lower::{DecodeOp, Op};
use crate::kernels::NnKernels;
use crate::kernels::convmma::Tile;
use crate::kernels::norm::ARGMAX_NARROW_MAX;
use crate::net::RowForm;
use crate::net::fp16::Format;

impl Op {
    /// Whether the op needs the launchers [`super::Runner::with_transformer`] loads (the layer
    /// norms are the `norm` area's, which every runner has).
    #[must_use]
    pub fn needs_transformer(&self) -> bool {
        matches!(
            self,
            Self::Gelu(_)
                | Self::Rope(_)
                | Self::Sdpa(_)
                | Self::Rows(_)
                | Self::Transpose(_)
                | Self::Transpose16(_)
                | Self::Gelu16(_)
                | Self::Rope16(_)
                | Self::Sdpa16(_)
                | Self::Rows16(_)
        )
    }

    /// Whether the op needs the cuBLASLt products [`super::Runner::with_linear`] prepares.
    #[must_use]
    pub fn needs_linear(&self) -> bool {
        matches!(
            self,
            Self::Linear(_) | Self::Linear16(_) | Self::LinearGelu16(_)
        )
    }

    /// Whether the op needs the `ocr16` area [`super::Runner::with_ocr16`] loads.
    #[must_use]
    pub fn needs_ocr16(&self) -> bool {
        matches!(
            self,
            Self::Window16(_) | Self::GlobalPool16(_) | Self::Scale16(_)
        )
    }

    /// Whether the op needs the `vit16` area [`super::Runner::with_vit16`] loads.
    #[must_use]
    pub fn needs_vit16(&self) -> bool {
        matches!(self, Self::SdpaFlash16(_))
    }

    /// Whether the op needs the `anchor` area [`super::Runner::with_anchor`] loads.
    #[must_use]
    pub fn needs_anchor(&self) -> bool {
        matches!(self, Self::Anchor(_))
    }

    /// Whether the op needs the `obb` area [`super::Runner::with_obb`] loads (the one-to-one
    /// oriented rows are written by it too).
    #[must_use]
    pub fn needs_obb(&self) -> bool {
        matches!(
            self,
            Self::ObbDecode(_)
                | Self::ObbNms(_)
                | Self::Decode(DecodeOp {
                    form: RowForm::Oriented,
                    ..
                })
        )
    }

    /// Whether the op needs the `convmma` area [`super::Runner::with_convmma`] loads.
    #[must_use]
    pub fn needs_convmma(&self) -> bool {
        matches!(
            self,
            Self::First16(_)
                | Self::ConvMma(_)
                | Self::ConvT2Mma(_)
                | Self::Dw16(_)
                | Self::Pool16(_)
                | Self::MaxBlur16(_)
                | Self::Prelu16(_)
                | Self::SeGate16(_)
                | Self::DwPair16(_)
                | Self::AttnFlash(_)
                | Self::Cast(_)
        )
    }

    /// Whether the op needs the `clip` area [`super::Runner::with_clip`] loads.
    #[must_use]
    pub fn needs_clip(&self) -> bool {
        matches!(self, Self::Scale(_) | Self::Gather(_) | Self::Eot(_))
    }

    /// The kernels this op launches, in launch order, as `(area, entry point)`; every entry is
    /// listed in its area's `ENTRIES` and `ABI` tables, which `tests/kernel_abi.rs` holds to the
    /// device source.
    #[must_use]
    pub fn entries(&self) -> &'static [(NnKernels, &'static str)] {
        use NnKernels::{
            Anchor, Attn, Clip, Conv, Convmma, Elementwise, Gelu, Norm, Obb, Ocr16, Vit16, Yolo,
        };
        match self {
            Self::First(_) => &[(Conv, "conv_first_u8_f32")],
            Self::Conv(c) if c.depthwise => &[(Conv, "conv_dw_f32")],
            Self::Conv(_) => &[(Conv, "conv_nhwc_f32")],
            Self::Pool(p) if p.upsample => &[(Yolo, "yolo_upsample2_f32")],
            Self::Pool(_) => &[(Yolo, "yolo_maxpool5_f32")],
            Self::MaxBlur(_) => &[(Conv, "conv_maxblur_f32")],
            Self::Window(_) => &[(Conv, "conv_window_f32")],
            Self::Attn(_) => &[(Yolo, "yolo_attn_f32")],
            Self::Decode(d) => decode_entries(d),
            // cuBLASLt, not a kernel of an area.
            Self::Linear(_) | Self::Linear16(_) | Self::LinearGelu16(_) | Self::Load(_) => &[],
            Self::LayerNorm(_) => &[(Norm, "norm_layernorm_f32")],
            Self::Gelu(_) => &[(Gelu, "gelu_erf_f32")],
            Self::Transpose(_) => &[(Elementwise, "elementwise_nhwc_to_nchw_f32")],
            Self::Rope(_) => &[(Attn, "attn_rope_f32")],
            Self::Sdpa(_) => &[(Attn, "attn_sdpa_f32")],
            Self::Rows(r) if r.add => &[(Attn, "attn_addrows_f32")],
            Self::Rows(_) => &[(Attn, "attn_setrows_f32")],
            Self::L2Norm(_) => &[(Norm, "norm_l2_f32")],
            Self::AvgPool(_) => &[(Yolo, "yolo_avgpool_f32")],
            Self::Softmax(_) => &[(Norm, "norm_softmax_f32")],
            Self::Dfl(_) => &[(Yolo, "yolo_dfl_f32")],
            Self::ObbDecode(_) => &[(Obb, "obb_decode_f32")],
            Self::ObbNms(n) if n.dims.nc <= ARGMAX_NARROW_MAX => &[
                (Norm, "norm_argmax_small_f32"),
                (Obb, "obb_suppress_f32"),
                (Norm, "norm_topk_select"),
                (Obb, "obb_rows_nms_f32"),
            ],
            Self::ObbNms(_) => &[
                (Norm, "norm_argmax_f32"),
                (Obb, "obb_suppress_f32"),
                (Norm, "norm_topk_select"),
                (Obb, "obb_rows_nms_f32"),
            ],
            Self::Prelu(_) => &[(Conv, "conv_prelu_f32")],
            Self::BoxDecode(_) => &[(Yolo, "yolo_boxes_f32")],
            Self::Anchor(_) => &[(Anchor, "anchor_decode_f32")],
            Self::Nms(n) if n.nc <= ARGMAX_NARROW_MAX => &[
                (Norm, "norm_argmax_small_f32"),
                (Yolo, "yolo_nms_f32"),
                (Yolo, "yolo_rows_nms_f32"),
            ],
            Self::Nms(_) => &[
                (Norm, "norm_argmax_f32"),
                (Yolo, "yolo_nms_f32"),
                (Yolo, "yolo_rows_nms_f32"),
            ],
            Self::ConvT2(_) => &[(Yolo, "yolo_convt2_f32")],
            Self::RowsExtra(_) => &[(Yolo, "yolo_rows_extra_f32")],
            Self::Keypoints(_) => &[(Yolo, "yolo_kpts_f32")],
            Self::Masks(_) => &[(Yolo, "yolo_mask_logits_f32"), (Yolo, "yolo_masks_f32")],
            Self::Scale(_) => &[(Clip, "clip_scale_f32")],
            Self::Gather(_) => &[(Clip, "clip_gather_f32")],
            Self::Eot(_) => &[(Clip, "clip_eot_f32")],
            Self::First16(_) => &[(Convmma, "convmma_first_u8_f16")],
            Self::ConvMma(c) => tile_entry(c.tile),
            // Both launches are this entry.
            Self::ConvT2Mma(c) => tile_entry(c.tile),
            Self::Dw16(_) => &[(Convmma, "convmma_dw_f16")],
            Self::Pool16(p) if p.upsample => &[(Convmma, "convmma_upsample2_f16")],
            Self::Pool16(_) => &[(Convmma, "convmma_maxpool5_f16")],
            Self::MaxBlur16(_) => &[(Convmma, "convmma_maxblur_f16")],
            Self::Prelu16(_) => &[(Convmma, "convmma_prelu_f16")],
            Self::SeGate16(_) => &[(Convmma, "convmma_se_gate_f16")],
            Self::DwPair16(_) => &[(Convmma, "convmma_dwpair_f16")],
            Self::AttnFlash(_) => &[(Convmma, "convmma_attn_f16")],
            Self::Cast(c) if c.to == Format::F32 => &[(Convmma, "convmma_cast_f16_f32")],
            Self::Cast(_) => &[(Convmma, "convmma_cast_f32_f16")],
            Self::Window16(_) => &[(Ocr16, "ocr16_window_f16")],
            Self::GlobalPool16(_) => &[(Ocr16, "ocr16_gpool_f16")],
            Self::Scale16(_) => &[(Ocr16, "ocr16_scale_f16")],
            Self::Gelu16(_) => &[(Gelu, "gelu_erf_f16")],
            Self::Transpose16(_) => &[(Elementwise, "elementwise_nhwc_to_nchw_f16")],
            Self::LayerNorm16(_) => &[(Norm, "norm_layernorm_f16")],
            Self::Rope16(_) => &[(Attn, "attn_rope_f16")],
            Self::Sdpa16(_) => &[(Attn, "attn_sdpa_f16")],
            Self::SdpaFlash16(a) if a.shape.head_dim == 64 => &[(Vit16, "vit16_attn_h64_f16")],
            Self::SdpaFlash16(_) => &[(Vit16, "vit16_attn_h32_f16")],
            Self::Rows16(r) if r.add => &[(Attn, "attn_addrows_f16")],
            Self::Rows16(_) => &[(Attn, "attn_setrows_f16")],
        }
    }
}

/// The end-to-end decode's launches: the arg-max entry its class count takes (the launcher's
/// rule, `Norm::argmax`), none for one class ([`DecodeOp::one_class`]).
fn decode_entries(d: &DecodeOp) -> &'static [(NnKernels, &'static str)] {
    use NnKernels::{Norm, Obb, Yolo};
    let oriented = d.form == RowForm::Oriented;
    let all: &'static [(NnKernels, &'static str)] = match (oriented, d.dims.nc <= ARGMAX_NARROW_MAX)
    {
        (false, true) => &[
            (Norm, "norm_argmax_small_f32"),
            (Norm, "norm_topk_select"),
            (Yolo, "yolo_gather_scores_f32"),
            (Norm, "norm_topk_select"),
            (Yolo, "yolo_decode_rows_f32"),
        ],
        (false, false) => &[
            (Norm, "norm_argmax_f32"),
            (Norm, "norm_topk_select"),
            (Yolo, "yolo_gather_scores_f32"),
            (Norm, "norm_topk_select"),
            (Yolo, "yolo_decode_rows_f32"),
        ],
        (true, true) => &[
            (Norm, "norm_argmax_small_f32"),
            (Norm, "norm_topk_select"),
            (Yolo, "yolo_gather_scores_f32"),
            (Norm, "norm_topk_select"),
            (Obb, "obb_rows_topk_f32"),
        ],
        (true, false) => &[
            (Norm, "norm_argmax_f32"),
            (Norm, "norm_topk_select"),
            (Yolo, "yolo_gather_scores_f32"),
            (Norm, "norm_topk_select"),
            (Obb, "obb_rows_topk_f32"),
        ],
    };
    match all {
        [_argmax, rest @ ..] if d.one_class() => rest,
        _ => all,
    }
}

fn tile_entry(tile: Tile) -> &'static [(NnKernels, &'static str)] {
    match tile {
        Tile::T128x256 => &[(NnKernels::Convmma, "convmma_f16_t128x256")],
        Tile::T128x128 => &[(NnKernels::Convmma, "convmma_f16_t128x128")],
        Tile::T128x64 => &[(NnKernels::Convmma, "convmma_f16_t128x64")],
        Tile::T64x128 => &[(NnKernels::Convmma, "convmma_f16_t64x128")],
        Tile::T64x64W8 => &[(NnKernels::Convmma, "convmma_f16_t64x64w8")],
        Tile::T64x64W4 => &[(NnKernels::Convmma, "convmma_f16_t64x64w4")],
        Tile::T64x32 => &[(NnKernels::Convmma, "convmma_f16_t64x32")],
        Tile::T32x32 => &[(NnKernels::Convmma, "convmma_f16_t32x32")],
    }
}
