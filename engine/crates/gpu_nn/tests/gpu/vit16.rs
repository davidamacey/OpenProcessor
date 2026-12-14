//! The `vit16` area (tensor-core attention, compute capability 8.0 and newer) on a real device: the
//! kernels of heads of 64 and 32 channels against the f64 oracle on the same FP16 values, judged under
//! the derived bound of `tests/common/fp16_bound.rs` (the row of `engine/kernels/tolerances.toml`
//! holds `max_scaled_excess = 1`). The cases are the shapes the vision transformers run: a fused
//! `qkv` buffer (self-attention over a query count that is not a multiple of a block and a key count
//! that is not a multiple of a tile), the pooling head's one query over keys and values in a buffer of
//! their own, and an output wider than its channels. A card below compute capability 8.0 skips.

use std::sync::Arc;

use cudakit::{Error, cudarc::driver::CudaStream};
use gpu_nn::kernels::attn::{Operand, SdpaOperands, Target};
use gpu_nn::kernels::vit16::Vit16;
use gpu_nn::reference::attn::{SdpaViews, sdpa_oracle};
use gpu_nn::shape::{Layout, SdpaShape};
use half::f16;

use crate::common::{halves, passes, round16, values, wide};
use crate::device::open;
use crate::fp16_bound::{ContextDims, cmp16_bounded, context_bound};

fn bits(v: &[f16]) -> Vec<u16> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One case: `batch` images, `lq` queries over `lk` keys, `heads` heads of `head_dim`. The queries,
/// keys and values are the three slices of a fused buffer (`fused`) or the queries have a buffer of their
/// own and the keys and values share another (the pooling head); the output has `pad` extra channels.
struct Case {
    batch: usize,
    lq: usize,
    lk: usize,
    heads: usize,
    head_dim: usize,
    fused: bool,
    pad: usize,
    seed: u32,
}

/// Where the queries, keys, values and output of a case sit: the layouts and the channel offset of
/// each in its buffer.
struct Placement {
    q: Layout,
    kv: Layout,
    out: Layout,
    offsets: (usize, usize, usize),
}

fn placement(case: &Case, c: usize) -> Placement {
    let Case {
        lq, lk, fused, pad, ..
    } = *case;
    // Fused: `[q | k | v]` per token for lq == lk. Otherwise queries `[lq][c]` and `[k | v]` per key.
    let (q, kv, offsets) = if fused {
        let l = Layout {
            pix: 3 * c,
            img: lq * 3 * c,
        };
        (l, l, (0, c, 2 * c))
    } else {
        (
            Layout::dense(lq, 1, c),
            Layout {
                pix: 2 * c,
                img: lk * 2 * c,
            },
            (0, 0, c),
        )
    };
    Placement {
        q,
        kv,
        out: Layout {
            pix: c + pad,
            img: lq * (c + pad),
        },
        offsets,
    }
}

/// The host values of a case: the buffer of keys and values (and queries when fused) and the
/// buffer of the queries when they have one of their own.
struct Inputs {
    kv: Vec<f16>,
    q_own: Vec<f16>,
}

impl Inputs {
    fn new(case: &Case, c: usize) -> Self {
        let Case {
            batch,
            lq,
            lk,
            fused,
            seed,
            ..
        } = *case;
        Self {
            kv: halves(&values(
                batch * lk * (if fused { 3 } else { 2 }) * c,
                seed,
                -1.5,
                1.5,
            )),
            q_own: halves(&values(batch * lq * c, seed + 7, -1.5, 1.5)),
        }
    }

    fn queries(&self, fused: bool) -> &[f16] {
        if fused { &self.kv } else { &self.q_own }
    }
}

/// The kernel's output as the case's `batch * lq * c` values, and the raw buffer with its padding.
fn on_device(
    (kernel, stream): (&Vit16, &Arc<CudaStream>),
    (case, shape): (&Case, &SdpaShape),
    (place, inputs): (&Placement, &Inputs),
) -> Result<(Vec<f16>, Vec<f16>), Error> {
    let c = case.heads * case.head_dim;
    let (d_kv, d_q) = (
        stream.clone_htod(&bits(&inputs.kv))?,
        stream.clone_htod(&bits(inputs.queries(case.fused)))?,
    );
    let mut out = stream.alloc_zeros::<u16>(case.batch * case.lq * (c + case.pad))?;
    let (q_off, k_off, v_off) = place.offsets;
    let (q_view, k_view, v_view) = (d_q.slice(q_off..), d_kv.slice(k_off..), d_kv.slice(v_off..));
    kernel.attention(
        stream,
        shape,
        SdpaOperands {
            q: Operand {
                data: &q_view,
                layout: place.q,
            },
            k: Operand {
                data: &k_view,
                layout: place.kv,
            },
            v: Operand {
                data: &v_view,
                layout: place.kv,
            },
            out: Target {
                data: &mut out.as_view_mut(),
                layout: place.out,
            },
        },
    )?;
    let raw: Vec<f16> = stream
        .clone_dtoh(&out)?
        .iter()
        .map(|b| f16::from_bits(*b))
        .collect();
    let got = (0..case.batch)
        .flat_map(|n| (0..case.lq).flat_map(move |t| (0..c).map(move |e| (n, t, e))))
        .map(|(n, t, e)| raw[place.out.at(n, t, e)])
        .collect();
    Ok((got, raw))
}

/// The f64 oracle's answer on the same FP16 values rounded once, and the bound each element is
/// judged under.
fn oracle(
    (case, shape): (&Case, &SdpaShape),
    (place, inputs): (&Placement, &Inputs),
) -> (Vec<f16>, Vec<f64>) {
    let (wq, wkv) = (wide(inputs.queries(case.fused)), wide(&inputs.kv));
    let (q_off, k_off, v_off) = place.offsets;
    let want_wide = sdpa_oracle(
        shape,
        &SdpaViews {
            q: (&wq[q_off..], place.q),
            k: (&wkv[k_off..], place.kv),
            v: (&wkv[v_off..], place.kv),
        },
    );
    let head_dim = case.head_dim;
    let at = |buffer: &[f64], layout: Layout, off: usize| {
        let buffer = buffer.to_vec();
        move |n: usize, t: usize, head: usize, e: usize| {
            buffer[layout.at(n, t, off + head * head_dim + e)]
        }
    };
    let (q_at, k_at, v_at) = (
        at(&wq, place.q, q_off),
        at(&wkv, place.kv, k_off),
        at(&wkv, place.kv, v_off),
    );
    let bound = context_bound(
        &ContextDims {
            batch: case.batch,
            queries: case.lq,
            keys: case.lk,
            heads: case.heads,
            key_dim: head_dim,
            value_dim: head_dim,
            scale: shape.scale,
        },
        &q_at,
        &k_at,
        &v_at,
    );
    (round16(want_wide.iter().copied()), bound)
}

fn run(case: &Case) -> Result<(), Error> {
    let rt = open()?;
    let kernel = Vit16::load(&rt)?;
    let c = case.heads * case.head_dim;
    let shape = SdpaShape {
        batch: case.batch,
        lq: case.lq,
        lk: case.lk,
        heads: case.heads,
        head_dim: case.head_dim,
        scale: (case.head_dim as f32).powf(-0.5),
        causal: false,
    };
    let (place, inputs) = (placement(case, c), Inputs::new(case, c));
    let (got, raw) = on_device((&kernel, rt.stream()), (case, &shape), (&place, &inputs))?;
    let (want, bound) = oracle((case, &shape), (&place, &inputs));
    let Case {
        batch,
        lq,
        lk,
        heads,
        head_dim,
        fused,
        pad,
        ..
    } = *case;
    let agreement = cmp16_bounded(&got, &want, &bound);
    passes(
        &format!("vit16_attn_h{head_dim}_f16"),
        &format!(
            "{batch} images, {lq} queries over {lk} keys, {heads} heads of {head_dim}, {} output pad {pad}",
            if fused {
                "fused qkv"
            } else {
                "separate q and kv"
            }
        ),
        &agreement,
    );
    // Rows past the channels the kernel owns are untouched.
    if pad > 0 {
        assert!(
            (0..batch * lq).all(|row| raw[row * (c + pad) + c..(row + 1) * (c + pad)]
                .iter()
                .all(|b| b.to_bits() == 0)),
            "the output padding was written"
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_head_of_64_attends_over_a_fused_qkv_buffer_on_the_device() -> Result<(), Error> {
    // 70 queries (a block owns 64) over 70 keys (a tile holds 64): a partial block and a partial tile.
    run(&Case {
        batch: 2,
        lq: 70,
        lk: 70,
        heads: 3,
        head_dim: 64,
        fused: true,
        pad: 0,
        seed: 91,
    })?;
    // Two whole tiles and a block exactly.
    run(&Case {
        batch: 1,
        lq: 128,
        lk: 128,
        heads: 2,
        head_dim: 64,
        fused: true,
        pad: 0,
        seed: 92,
    })
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_head_of_64_pools_one_query_over_keys_and_values_of_their_own_on_the_device()
-> Result<(), Error> {
    run(&Case {
        batch: 2,
        lq: 1,
        lk: 201,
        heads: 2,
        head_dim: 64,
        fused: false,
        pad: 0,
        seed: 93,
    })
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_head_of_32_and_a_wider_output_are_exact_on_the_device() -> Result<(), Error> {
    run(&Case {
        batch: 2,
        lq: 70,
        lk: 70,
        heads: 4,
        head_dim: 32,
        fused: true,
        pad: 8,
        seed: 94,
    })?;
    run(&Case {
        batch: 1,
        lq: 5,
        lk: 33,
        heads: 2,
        head_dim: 32,
        fused: false,
        pad: 0,
        seed: 95,
    })
}
