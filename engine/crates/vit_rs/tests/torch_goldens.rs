//! The FP32 reference of every block, of the tables and of the whole model against `PyTorch`'s
//! tensors on the committed synthetic fixtures (`tests/fixtures/make_fixtures.py`, random weights
//! in the real model's shapes: heads of 64, the rotary grid, the pooling head).

mod common;

use common::{BUCKETS, Golden, assert_close, tiny};
use gpu_nn::reference::attn::rope;
use gpu_nn::shape::{Layout, RopeShape};
use vit_rs::reference::forward;
use vit_rs::reference::ops::{attention, gelu, l2_normalize, layer_norm, linear, rope_interleaved};
use vit_rs::weights::tables::{
    head_permutation, interpolate_grid, rope_tables_half_split, rope_tables_interleaved,
};

#[test]
fn single_ops_match_pytorch() {
    let g = Golden::read();
    assert_close(
        "layer norm",
        &layer_norm(
            &g.f32s("op/ln_in"),
            128,
            (&g.f32s("op/ln_w"), &g.f32s("op/ln_b")),
            1e-5,
        ),
        &g.f32s("op/ln_out"),
        1e-5,
    );
    assert_close(
        "linear",
        &linear(
            &g.f32s("op/linear_in"),
            128,
            &g.f32s("op/linear_w"),
            &g.f32s("op/linear_b"),
        ),
        &g.f32s("op/linear_out"),
        1e-5,
    );
    assert_close(
        "exact GELU",
        &gelu(&g.f32s("op/gelu_in")),
        &g.f32s("op/gelu_out"),
        1e-5,
    );
    // Heads are the leading axis in the fixture; the reference takes [tokens][heads * dim].
    let to_tokens = |name: &str| -> Vec<f32> {
        let heads = g.f32s(name);
        let tokens = heads.len() / (2 * 64);
        (0..tokens)
            .flat_map(|t| (0..2).flat_map(move |h| (0..64).map(move |d| (h, t, d))))
            .map(|(h, t, d)| heads[(h * tokens + t) * 64 + d])
            .collect()
    };
    assert_close(
        "attention",
        &attention(
            (
                &to_tokens("op/attn_q"),
                &to_tokens("op/attn_k"),
                &to_tokens("op/attn_v"),
            ),
            2,
            64,
            64f64.powf(-0.5),
        ),
        &to_tokens("op/attn_out"),
        1e-5,
    );
    assert_close(
        "L2 normalisation",
        &l2_normalize(&g.f32s("op/l2_in")[..80], 1e-12),
        &g.f32s("op/l2_out")[..80],
        1e-6,
    );
}

#[test]
fn the_tables_of_each_bucket_match_pytorch() {
    let (_, spec, ckpt) = tiny();
    let g = Golden::read();
    let w = spec.width;
    for size in BUCKETS {
        let bucket = spec.bucket((size, size)).expect("a bucket");
        let grid = (bucket.grid_h, bucket.grid_w);
        let (cos, sin) = rope_tables_interleaved(spec.head_dim(), grid, spec.rope_theta);
        assert_close(
            &format!("{size} px rope cos"),
            &cos,
            &g.f32s(&format!("s{size}/rope_cos")),
            1e-5,
        );
        assert_close(
            &format!("{size} px rope sin"),
            &sin,
            &g.f32s(&format!("s{size}/rope_sin")),
            1e-5,
        );
        let pos = ckpt.get("positional_embedding").expect("positions");
        let patches = interpolate_grid(&pos[w..], 8, grid, w);
        let table: Vec<f32> = pos[..w].iter().chain(&patches).copied().collect();
        assert_close(
            &format!("{size} px position embedding"),
            &table,
            &g.f32s(&format!("s{size}/posemb")),
            1e-6,
        );
    }
}

/// The shipped permutation (`export/pe_rope_layout.py`): rotating the interleaved pairs of `PyTorch`
/// equals rotating the half-split channels with the permuted tables, then un-permuting.
#[test]
fn the_half_split_rotation_with_permuted_channels_is_pytorchs_rotation() {
    let g = Golden::read();
    let (heads, tokens, hd) = (2, 37, 64);
    let to_tokens = |name: &str| -> Vec<f32> {
        let h = g.f32s(name);
        (0..tokens)
            .flat_map(|t| (0..heads).flat_map(move |hh| (0..hd).map(move |d| (hh, t, d))))
            .map(|(hh, t, d)| h[(hh * tokens + t) * hd + d])
            .collect()
    };
    let (input, want) = (to_tokens("op/rope_in"), to_tokens("op/rope_out"));
    let order = head_permutation(hd);
    let permute = |x: &[f32]| -> Vec<f32> {
        x.chunks(hd)
            .flat_map(|head| order.iter().map(|c| head[*c]))
            .collect()
    };
    let (cos, sin) = rope_tables_half_split(hd, (6, 6), 10_000.0);
    let shape = RopeShape {
        batch: 1,
        tokens,
        heads,
        head_dim: hd,
    };
    let layout = Layout {
        pix: heads * hd,
        img: tokens * heads * hd,
    };
    let rotated = rope(&shape, &permute(&input), layout, &cos, &sin);
    assert_close(
        "half-split rotation of permuted channels",
        &rotated,
        &permute(&want),
        1e-5,
    );
    // And the reference's own interleaved rotation is PyTorch's.
    let (icos, isin) = rope_tables_interleaved(hd, (6, 6), 10_000.0);
    assert_close(
        "interleaved rotation",
        &rope_interleaved(&input, heads, hd, (&icos, &isin)),
        &want,
        1e-5,
    );
}

#[test]
fn the_reference_model_matches_pytorch_at_every_stage_of_both_buckets() {
    let (_, spec, ckpt) = tiny();
    let g = Golden::read();
    for size in BUCKETS {
        for k in 0..2 {
            let prefix = format!("s{size}/{k}");
            let stages = forward(
                &spec,
                &ckpt,
                (size, size),
                &g.u8s(&format!("{prefix}/image")),
            )
            .expect("a pass");
            assert_close(
                &format!("{prefix} embedded"),
                &stages.embedded,
                &g.f32s(&format!("{prefix}/embedded")),
                1e-4,
            );
            for (i, block) in stages.blocks.iter().enumerate() {
                assert_close(
                    &format!("{prefix} block {i}"),
                    block,
                    &g.f32s(&format!("{prefix}/block.{i}")),
                    1e-4,
                );
            }
            assert_close(
                &format!("{prefix} normed"),
                &stages.normed,
                &g.f32s(&format!("{prefix}/normed")),
                1e-4,
            );
            assert_close(
                &format!("{prefix} pooled"),
                &stages.pooled,
                &g.f32s(&format!("{prefix}/pooled")),
                1e-4,
            );
            assert_close(
                &format!("{prefix} embedding"),
                &stages.embedding,
                &g.f32s(&format!("{prefix}/embedding")),
                1e-4,
            );
        }
    }
}
