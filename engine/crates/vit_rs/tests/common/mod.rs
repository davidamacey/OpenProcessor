//! Helpers of the integration tests: the committed synthetic fixtures and tolerance checks.

#![allow(
    dead_code,
    reason = "each integration test uses a different subset of the helpers"
)]

use std::path::{Path, PathBuf};

use gpu_nn::net::cuda::{Op, launches};
use gpu_nn::net::host::word_index;
use gpu_nn::net::{Program, Step, View};
use gpu_nn::shape::Layout;
use safetensors::SafeTensors;
use vit_rs::arch::{PeSpec, expected_tensors};
use vit_rs::manifest::Manifest;
use vit_rs::mobileclip::{self, MciSpec};
use vit_rs::plan;
use vit_rs::text::{self, TextSpec};
use vit_rs::weights::{self, Checkpoint, layout::f32_le};

/// The two buckets of the tiny model and its two golden images per bucket.
pub const BUCKETS: [usize; 2] = [32, 24];

/// The committed fixture folder `name` (`tests/fixtures/make_fixtures.py` and
/// `make_clip_fixtures.py` wrote them).
pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// The folder of the tiny PE model.
pub fn tiny_dir() -> PathBuf {
    fixture("tiny_pe")
}

/// The tiny model: manifest, spec and the verified checkpoint.
pub fn tiny() -> (Manifest, PeSpec, Checkpoint) {
    let manifest = Manifest::read(&tiny_dir()).expect("the fixture's model.json");
    let spec = PeSpec::from_manifest(&manifest).expect("the fixture's spec");
    let ckpt = weights::read(&tiny_dir(), &manifest, &expected_tensors(&spec))
        .expect("the fixture's weights");
    (manifest, spec, ckpt)
}

/// `PyTorch`'s tensors of the tiny model.
pub struct Golden(Vec<u8>);

impl Golden {
    /// Reads `golden.safetensors` of the tiny PE model.
    pub fn read() -> Self {
        Self::open(&tiny_dir())
    }

    /// Reads `golden.safetensors` of the fixture folder `dir`.
    pub fn open(dir: &Path) -> Self {
        Self::open_file(&dir.join("golden.safetensors"))
    }

    /// Reads the safetensors file `path`.
    pub fn open_file(path: &Path) -> Self {
        Self(std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
    }

    /// The `i32` values of `name`.
    pub fn i32s(&self, name: &str) -> Vec<i32> {
        let store = SafeTensors::deserialize(&self.0).expect("a safetensors file");
        store
            .tensor(name)
            .unwrap_or_else(|_| panic!("{name}"))
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect()
    }

    /// The values of the `int64` tensor `name`.
    pub fn i64s(&self, name: &str) -> Vec<i64> {
        let store = SafeTensors::deserialize(&self.0).expect("a safetensors file");
        store
            .tensor(name)
            .unwrap_or_else(|_| panic!("{name}"))
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect()
    }

    /// The FP32 values of `name`.
    pub fn f32s(&self, name: &str) -> Vec<f32> {
        let store = SafeTensors::deserialize(&self.0).expect("a safetensors file");
        f32_le(
            store
                .tensor(name)
                .unwrap_or_else(|_| panic!("{name}"))
                .data(),
        )
    }

    /// The bytes of the `uint8` tensor `name`.
    pub fn u8s(&self, name: &str) -> Vec<u8> {
        let store = SafeTensors::deserialize(&self.0).expect("a safetensors file");
        store
            .tensor(name)
            .unwrap_or_else(|_| panic!("{name}"))
            .data()
            .to_vec()
    }
}

/// Asserts the largest difference of `got` from `want` is at most `tol` of the largest `|want|`
/// (the converter's own measure of agreement, `weights/reference.py`).
pub fn assert_close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst <= tol * scale,
        "{what}: worst difference {worst} is {} of the scale {scale} (limit {tol})",
        worst / scale
    );
}

/// The tiny MobileCLIP image tower: manifest, spec and the verified checkpoint.
pub fn image_tower() -> (Manifest, MciSpec, Checkpoint) {
    let dir = fixture("tiny_mci");
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = MciSpec::from_manifest(&manifest).expect("spec");
    let plan = mobileclip::expected_tensors(&spec, &manifest).expect("tensors");
    let ckpt = weights::read(&dir, &manifest, &plan).expect("weights");
    (manifest, spec, ckpt)
}

/// A tiny text tower (`tiny_mc_text` or `tiny_pe_text`): manifest, spec and checkpoint.
pub fn text_tower(folder: &str) -> (Manifest, TextSpec, Checkpoint) {
    let dir = fixture(folder);
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = TextSpec::from_manifest(&manifest).expect("spec");
    let ckpt = weights::read(&dir, &manifest, &text::expected_tensors(&spec)).expect("weights");
    (manifest, spec, ckpt)
}

/// `(view, slot, layout, written)` of every view of `step` in the pool of its role.
fn lowered_views(program: &Program, step: &Step, op: &Op) -> Vec<(View, usize, Layout, bool)> {
    let whole = |view: View| {
        let b = program.buffers[view.buf.0 as usize];
        Layout {
            pix: b.c,
            img: b.rows * b.c,
        }
    };
    match (step, op) {
        (Step::First(f), Op::First(o)) => vec![(f.dst, o.dst.slot, o.dst.layout, true)],
        (Step::Conv(c), Op::Conv(o)) => {
            let mut v = vec![
                (c.src, o.src.slot, o.src.layout, false),
                (c.dst, o.dst.slot, o.dst.layout, true),
            ];
            if let (Some(r), Some(ro)) = (c.residual, o.residual) {
                v.push((r, ro.slot, ro.layout, false));
            }
            v
        }
        (Step::GlobalPool(p), Op::AvgPool(o)) => vec![
            (p.src, o.src.slot, o.src.layout, false),
            (p.dst, o.dst.slot, o.dst.layout, true),
        ],
        (Step::ChannelScale(s), Op::Scale(o)) => vec![
            (s.x, o.x.slot, o.x.layout, true),
            (s.gate, o.gate.slot, o.gate.layout, false),
        ],
        (Step::Gather(g), Op::Gather(o)) => vec![(g.dst, o.dst.slot, o.dst.layout, true)],
        (Step::PoolEot(p), Op::Eot(o)) => vec![
            (p.src, o.src.slot, o.src.layout, false),
            (p.dst, o.dst.slot, o.dst.layout, true),
        ],
        (Step::Linear(l), Op::Linear(o)) => vec![
            (l.src, o.src.slot, o.src.layout, false),
            (l.dst, o.dst.slot, o.dst.layout, true),
        ],
        (Step::LayerNorm(n), Op::LayerNorm(o)) => vec![
            (n.src, o.src, whole(n.src), false),
            (n.dst, o.dst, whole(n.dst), true),
        ],
        (Step::Gelu(g), Op::Gelu(o)) => vec![(g.x, o.x, whole(g.x), true)],
        (Step::Rope(r), Op::Rope(o)) => vec![(r.x, o.x.slot, o.x.layout, true)],
        (Step::Sdpa(a), Op::Sdpa(o)) => vec![
            (a.q, o.q.slot, o.q.layout, false),
            (a.k, o.k.slot, o.k.layout, false),
            (a.v, o.v.slot, o.v.layout, false),
            (a.out, o.out.slot, o.out.layout, true),
        ],
        (Step::AddRows(r) | Step::SetRows(r), Op::Rows(o)) => {
            vec![(r.x, o.x.slot, o.x.layout, true)]
        }
        (Step::L2Norm(n), Op::L2Norm(o)) => vec![
            (n.src, o.src, whole(n.src), false),
            (n.dst, o.dst, whole(n.dst), true),
        ],
        _ => Vec::new(),
    }
}

/// Lowers `program` for `batch` images and checks that every view of every step starts at the
/// arena element the host runner uses for it (the first and last pixel and every channel of the
/// view) and that every step has views to compare; returns the elements compared.
pub fn assert_lowering_matches_host(program: &Program, batch: usize) -> usize {
    let arena = plan::arena(program, batch).expect("a plan");
    let launch = launches(program, &arena, batch).expect("the program lowers to launches");
    assert_eq!(launch.ops.len(), program.steps.len());
    assert!(launch.arena_bytes <= arena.total_bytes);
    let mut compared = 0;
    for (step, op) in program.steps.iter().zip(&launch.ops) {
        let views = lowered_views(program, step, op);
        assert!(!views.is_empty(), "no operands compared for {step:?}");
        for (view, slot, layout, written) in views {
            let pool = if written {
                &launch.pools.f32_write
            } else {
                &launch.pools.f32_read
            };
            let at = pool.as_slice()[slot];
            let rows = program.buffers[view.buf.0 as usize].rows - view.row_off;
            for n in 0..batch {
                for p in [0, rows - 1] {
                    for c in 0..view.c {
                        assert_eq!(
                            (at.byte / 4) as usize + layout.at(n, p, c),
                            word_index(program, &arena, view, (n, p, c)),
                            "{view:?} image {n} pixel {p} channel {c}"
                        );
                        compared += 1;
                    }
                }
            }
        }
    }
    compared
}

/// The two golden rows of a text fixture, zero-padded to `len` ids (the variable-length tower's
/// rows have 9 and 8 ids, the fixed-length one's are already padded).
pub fn padded_rows(folder: &str, len: usize) -> Vec<Vec<i64>> {
    let golden = Golden::open(&fixture(folder));
    ["row0", "row1"]
        .iter()
        .map(|r| {
            let mut ids = golden.i64s(&format!("{r}.ids"));
            ids.resize(len, 0);
            ids
        })
        .collect()
}
