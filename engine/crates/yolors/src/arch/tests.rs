//! Every block against the reference and against `PyTorch`, on the committed per-block fixtures
//! (`tests/fixtures/blocks.safetensors`, random weights, written by `make_fixtures.py` from
//! Ultralytics' own modules).
//!
//! Two comparisons per case. The FP32 host reference (`reference::Block`, NCHW, the checkpoint's
//! layouts) must match `PyTorch`'s output; and the lowering of the block (views, fused residuals,
//! concatenations as channel ranges, `OHWI` weights) run by the host runner of `gpu_nn` on a
//! memory-planned arena must match the reference.

use std::collections::BTreeMap;
use std::path::PathBuf;

use gpu_nn::net::fp16::Precision;
use gpu_nn::net::host::{Feed, run_with};
use safetensors::SafeTensors;

use super::blocks::{attention, bottleneck, c2, c2f, c2psa, c3k, c3k2, conv, psa_block, sppf};
use super::graph::{Lowering, Map, WeightPlan};
use crate::plan;
use crate::reference::{Block, BlockKind, C3k2Mode, Tensor, Weights};
use crate::weights::layout::relayout;
use gpu_nn::shape::Activation;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

struct Case {
    name: String,
    params: serde_json::Value,
    tensors: BTreeMap<String, Tensor>,
}

fn tensor_of(view: &safetensors::tensor::TensorView<'_>) -> Tensor {
    Tensor::new(
        view.shape().to_vec(),
        gpu_runtime::checkpoint::f32_le(view.data()),
    )
}

fn cases() -> Vec<Case> {
    let bytes = std::fs::read(dir().join("blocks.safetensors")).expect("blocks.safetensors");
    let store = SafeTensors::deserialize(&bytes).expect("a safetensors file");
    let meta: BTreeMap<String, serde_json::Value> = serde_json::from_str(
        &std::fs::read_to_string(dir().join("blocks.json")).expect("blocks.json"),
    )
    .expect("json");
    meta.into_iter()
        .map(|(name, params)| {
            let prefix = format!("{name}/");
            let tensors = store
                .tensors()
                .into_iter()
                .filter_map(|(key, view)| {
                    key.strip_prefix(&prefix)
                        .map(|rest| (rest.to_owned(), tensor_of(&view)))
                })
                .collect();
            Case {
                name,
                params,
                tensors,
            }
        })
        .collect()
}

/// The case's weights as the reference reads them: names under the block name `blk`.
fn reference_weights(case: &Case) -> Weights {
    let mut w = Weights::new();
    for (name, t) in case.tensors.iter().filter(|(n, _)| !n.starts_with('@')) {
        w.insert(&format!("blk.{name}"), t.clone());
    }
    w
}

fn param(case: &Case, key: &str) -> usize {
    case.params[key]
        .as_u64()
        .unwrap_or_else(|| panic!("{}: no {key}", case.name)) as usize
}

fn flag(case: &Case, key: &str) -> bool {
    case.params[key]
        .as_bool()
        .unwrap_or_else(|| panic!("{}: no {key}", case.name))
}

fn kind_of(case: &Case) -> BlockKind {
    let mode = || match case.params["mode"].as_str() {
        Some("c3k") => C3k2Mode::C3k,
        Some("attn") => C3k2Mode::Attn,
        _ => C3k2Mode::Bottleneck,
    };
    match case.params["kind"].as_str().expect("a kind") {
        "conv" => BlockKind::Conv {
            stride: param(case, "s"),
            silu: case.params["act"] == "silu",
        },
        "bottleneck" => BlockKind::Bottleneck {
            add: flag(case, "add"),
        },
        "c2" => BlockKind::C2 {
            n: param(case, "n"),
            shortcut: case.params.get("shortcut").is_none_or(|v| v == true),
        },
        "c2f" => BlockKind::C2f {
            n: param(case, "n"),
            shortcut: case.params.get("shortcut").is_none_or(|v| v == true),
        },
        "c3" => BlockKind::C3 {
            n: param(case, "n"),
            shortcut: case.params.get("shortcut").is_none_or(|v| v == true),
        },
        "c3k" => BlockKind::C3k {
            n: param(case, "n"),
        },
        "c3k2" => BlockKind::C3k2 {
            n: param(case, "n"),
            mode: mode(),
        },
        "sppf" => BlockKind::Sppf {
            add: flag(case, "add"),
            silu: false,
        },
        "attention" => BlockKind::Attention {
            heads: param(case, "heads"),
        },
        "psablock" => BlockKind::PsaBlock {
            heads: param(case, "heads"),
        },
        "c2psa" => BlockKind::C2psa {
            n: param(case, "n"),
        },
        other => panic!("unknown block kind {other}"),
    }
}

fn close(what: &str, got: &[f32], want: &[f32], rtol: f32) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-5 + rtol * w.abs(),
            "{what} [{i}]: {g} against {w}"
        );
    }
}

#[test]
fn the_reference_of_every_block_matches_pytorch() {
    for case in cases() {
        let input = &case.tensors["@input"];
        let got = Block {
            kind: kind_of(&case),
        }
        .forward(&reference_weights(&case), "blk", input);
        assert_eq!(got.shape, case.tensors["@output"].shape, "{}", case.name);
        close(&case.name, &got.data, &case.tensors["@output"].data, 2e-4);
    }
}

fn to_nhwc(t: &Tensor) -> Vec<f32> {
    let (_, c, h, w) = t.dims();
    let mut out = vec![0.0; t.data.len()];
    for (i, value) in t.data.iter().enumerate() {
        let (x, rest) = (i % w, i / w);
        let (y, rest) = (rest % h, rest / h);
        let (ch, ni) = (rest % c, rest / c);
        out[((ni * h + y) * w + x) * c + ch] = *value;
    }
    out
}

fn shape_of(case: &Case, name: &str) -> Vec<usize> {
    case.tensors[name].shape.clone()
}

/// Lowers the block of `case` reading `x` and returns its output map.
fn lower_case(lw: &mut Lowering, case: &Case, x: Map) -> Map {
    let c = |name: &str| shape_of(case, name)[0];
    let hw = x.hw;
    match kind_of(case) {
        BlockKind::Conv { stride, silu } => {
            let act = if silu {
                Activation::Silu
            } else {
                Activation::None
            };
            if param_opt(case, "groups").is_some() {
                conv::dwconv_new(lw, "blk", x, param(case, "k"), act)
            } else {
                conv::conv_new(
                    lw,
                    "blk",
                    x,
                    c("conv.weight"),
                    (param(case, "k"), stride),
                    act,
                )
            }
        }
        BlockKind::Bottleneck { add } => {
            let out = lw.new_map(hw, c("cv2.conv.weight"));
            bottleneck::lower(lw, "blk", x, out, (c("cv1.conv.weight"), (3, 3), add));
            out
        }
        BlockKind::C2 { n, shortcut } => {
            let out = lw.new_map(hw, c("cv2.conv.weight"));
            c2::lower(lw, "blk", (x, out), (c("cv1.conv.weight") / 2, n, shortcut));
            out
        }
        BlockKind::C2f { n, shortcut } => {
            let out = lw.new_map(hw, c("cv2.conv.weight"));
            let hidden = c("cv1.conv.weight") / 2;
            c2f::lower(lw, "blk", (x, out), (hidden, n), |lw, nm, input, dst| {
                bottleneck::lower(lw, nm, input, dst, (hidden, (3, 3), shortcut));
                Ok(())
            })
            .expect("a C2f");
            out
        }
        BlockKind::C3k { n } => {
            let out = lw.new_map(hw, c("cv3.conv.weight"));
            let shape = c3k::Shape {
                hidden: c("cv1.conv.weight"),
                n,
                shortcut: true,
                kernels: (3, 3),
            };
            c3k::lower(lw, "blk", x, out, &shape);
            out
        }
        BlockKind::C3 { n, shortcut } => {
            let out = lw.new_map(hw, c("cv3.conv.weight"));
            let shape = c3k::Shape {
                hidden: c("cv1.conv.weight"),
                n,
                shortcut,
                kernels: (1, 3),
            };
            c3k::lower(lw, "blk", x, out, &shape);
            out
        }
        BlockKind::C3k2 { n, mode } => {
            let out = lw.new_map(hw, c("cv2.conv.weight"));
            let shape = c3k2::Shape {
                n,
                c3k: mode == C3k2Mode::C3k,
                hidden: c("cv1.conv.weight") / 2,
                attn: mode == C3k2Mode::Attn,
            };
            c3k2::lower(lw, "blk", x, out, &shape).expect("a C3k2");
            out
        }
        BlockKind::Sppf { add, silu } => {
            let out = lw.new_map(hw, c("cv2.conv.weight"));
            sppf::lower(lw, "blk", x, out, (5, 3, add, silu)).expect("an SPPF");
            out
        }
        BlockKind::Attention { heads } => {
            let out = lw.new_map(hw, x.view.c);
            attention::lower(lw, "blk", x, out, (heads, None)).expect("attention");
            out
        }
        BlockKind::PsaBlock { heads } => {
            let out = lw.new_map(hw, x.view.c);
            psa_block::lower(lw, "blk", x, out, heads).expect("a PSABlock");
            out
        }
        BlockKind::C2psa { n } => {
            let out = lw.new_map(hw, x.view.c);
            c2psa::lower(lw, "blk", x, out, n).expect("a C2PSA");
            out
        }
    }
}

fn param_opt(case: &Case, key: &str) -> Option<usize> {
    case.params[key].as_u64().map(|v| v as usize)
}

#[test]
fn the_lowering_of_every_block_matches_the_reference() {
    for case in cases() {
        let input = &case.tensors["@input"];
        let (batch, c, h, w) = input.dims();
        let mut lw = Lowering::new((0, 0));
        let x = lw.new_map((h, w), c);
        let out = lower_case(&mut lw, &case, x);
        let lowered = lw.finish(out.view.buf);
        let weights: Vec<Vec<f32>> = lowered
            .weights
            .iter()
            .map(|p| {
                relayout::<()>(p, |name| {
                    Ok(&case.tensors[name.strip_prefix("blk.").expect("a block tensor")].data)
                })
                .expect("a tensor")
            })
            .collect();
        lowered.program.validate().expect("a valid program");
        let arena = plan::arena(&lowered.program, batch, Precision::Fp32).expect("a plan");
        let feed = to_nhwc(input);
        let got = run_with(
            &lowered.program,
            &weights,
            &arena,
            batch,
            &[],
            &[Feed {
                buffer: x.view.buf,
                data: &feed,
            }],
        )
        .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let want = Block {
            kind: kind_of(&case),
        }
        .forward(&reference_weights(&case), "blk", input);
        close(&case.name, &got, &to_nhwc(&want), 2e-5);
        let names: Vec<String> = lowered
            .weights
            .iter()
            .flat_map(WeightPlan::parts)
            .map(|p| p.name)
            .collect();
        let listed: Vec<String> = case
            .tensors
            .keys()
            .filter(|k| !k.starts_with('@'))
            .map(|k| format!("blk.{k}"))
            .collect();
        let mut sorted: Vec<&str> = names.iter().map(String::as_str).collect();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            listed.iter().map(String::as_str).collect::<Vec<_>>(),
            "{}: tensors",
            case.name
        );
    }
}
