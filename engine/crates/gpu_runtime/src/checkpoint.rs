//! A model's checkpoint: the tensors of its safetensors file, verified against its manifest, and
//! the pieces every model family builds its program weights from.
//!
//! Loading is fail-closed (plan section 6.6): the tensors of the file and the manifest must be the
//! same set, and each tensor must be `F32` with the shape the architecture needs and the SHA-256
//! the manifest declares. The checks run in a fixed order: dtype, then shape, then digest. The
//! families differ in what they make of the verified tensors (a recipe of names and re-layouts), not
//! in how they read and check them, so this module owns the reading ([`read`]), the loop that turns
//! a plan of recipes into weights ([`build_weights`]) and the layout primitives the recipes share
//! ([`layout`]).

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::marker::PhantomData;
use std::path::Path;

use crate::manifest::{TableError, TensorEntry, check_tensor_table};
use crate::parallel;
use crate::weights::{Dtype, Sha256Digest, WeightError, WeightFile};

/// Why a model's weights were refused: the one error of every family's loader.
///
/// `S` is the family's own spec error (what a manifest or architecture that disagrees with the
/// tensors is reported as); the family names it once, as `type LoadError = ...<SpecError>`.
#[derive(Debug, thiserror::Error)]
pub enum LoadError<S> {
    /// The manifest or architecture disagrees with the tensors.
    #[error(transparent)]
    Spec(S),
    /// The file could not be mapped, a tensor is missing, or a declared digest is malformed.
    #[error(transparent)]
    File(#[from] WeightError),
    /// A tensor is not `F32`, has another shape than declared, another digest, or is missing from
    /// the checkpoint.
    #[error("tensor `{name}`: {reason}")]
    Tensor {
        /// The tensor name.
        name: String,
        /// What is wrong.
        reason: String,
    },
}

impl<S> LoadError<S> {
    /// A tensor refusal.
    #[must_use]
    pub fn tensor(name: &str, reason: String) -> Self {
        Self::Tensor {
            name: name.to_owned(),
            reason,
        }
    }
}

/// One tensor an architecture needs: its checkpoint name and shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorPlan {
    /// The tensor's name in the file.
    pub name: String,
    /// Its shape.
    pub shape: Vec<usize>,
}

impl TensorPlan {
    /// A tensor of `name` and `shape`.
    #[must_use]
    pub fn new(name: impl Into<String>, shape: &[usize]) -> Self {
        Self {
            name: name.into(),
            shape: shape.to_vec(),
        }
    }
}

fn pairs(plan: &[TensorPlan]) -> impl Iterator<Item = (&str, &[usize])> {
    plan.iter().map(|t| (t.name.as_str(), t.shape.as_slice()))
}

/// Checks that the manifest's table `listed` is exactly the tensors of `plan`, with their shapes.
///
/// # Errors
///
/// The first difference as the family's spec error `E`.
pub fn check_table<E: From<TableError>>(
    listed: &BTreeMap<String, TensorEntry>,
    plan: &[TensorPlan],
) -> Result<(), E> {
    check_tensor_table(listed, pairs(plan)).map_err(E::from)
}

/// [`check_table`], then [`read`] of the file at `path`: the whole fail-closed load of a model's
/// checkpoint.
///
/// # Errors
///
/// As [`check_table`] (as [`LoadError::Spec`]) and [`read`].
pub fn read_plan<S: From<TableError>>(
    path: &Path,
    listed: &BTreeMap<String, TensorEntry>,
    plan: &[TensorPlan],
) -> Result<Checkpoint<S>, LoadError<S>> {
    check_table(listed, plan).map_err(LoadError::Spec)?;
    read(path, listed, pairs(plan))
}

/// The tensors of a checkpoint by name, in the converter's layouts, verified.
///
/// `S` is the family's spec error, the parameter of its [`LoadError`].
pub struct Checkpoint<S>(BTreeMap<String, Vec<f32>>, PhantomData<fn() -> S>);

impl<S> Debug for Checkpoint<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Checkpoint").field(&self.0).finish()
    }
}

impl<S> Clone for Checkpoint<S> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

impl<S> Default for Checkpoint<S> {
    fn default() -> Self {
        Self(BTreeMap::new(), PhantomData)
    }
}

impl<S> FromIterator<(String, Vec<f32>)> for Checkpoint<S> {
    /// A checkpoint of `tensors`, unverified (tests that build one in memory).
    fn from_iter<I: IntoIterator<Item = (String, Vec<f32>)>>(tensors: I) -> Self {
        Self(tensors.into_iter().collect(), PhantomData)
    }
}

impl<S> Checkpoint<S> {
    /// A checkpoint of `tensors`, unverified (tests that build one in memory).
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn from_tensors(tensors: BTreeMap<String, Vec<f32>>) -> Self {
        Self(tensors, PhantomData)
    }

    /// The values of the tensor `name`.
    ///
    /// # Errors
    ///
    /// [`LoadError::Tensor`] when the checkpoint has none of that name.
    pub fn get(&self, name: &str) -> Result<&[f32], LoadError<S>> {
        self.0
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| LoadError::tensor(name, "not in the checkpoint".to_owned()))
    }

    /// The values of the tensor `name`, which must hold exactly `want` values.
    ///
    /// # Errors
    ///
    /// [`LoadError::Tensor`] when the tensor is missing or has another count.
    pub fn exact(&self, name: &str, want: usize) -> Result<&[f32], LoadError<S>> {
        let values = self.get(name)?;
        if values.len() == want {
            Ok(values)
        } else {
            Err(LoadError::tensor(
                name,
                format!("{} values, the recipe reads {want}", values.len()),
            ))
        }
    }
}

/// Little-endian `f32` values of a safetensors tensor's bytes.
#[must_use]
pub fn f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// Reads the safetensors file at `path` and verifies every `wanted` tensor (name and shape)
/// against the manifest's table `listed`.
///
/// The caller has checked that `listed` is exactly the wanted set ([`check_tensor_table`]).
///
/// # Errors
///
/// [`LoadError`] for a file that does not map, a tensor the file lacks, a tensor the file
/// holds that the manifest does not list, or a wanted tensor that is not `F32`, of another shape
/// or of another digest than the manifest declares.
pub fn read<'a, S>(
    path: &Path,
    listed: &BTreeMap<String, TensorEntry>,
    wanted: impl IntoIterator<Item = (&'a str, &'a [usize])>,
) -> Result<Checkpoint<S>, LoadError<S>> {
    let file = WeightFile::open(path)?;
    let tensors = file.tensors()?;
    if let Some(extra) = tensors
        .names()
        .into_iter()
        .find(|n| !listed.contains_key(*n))
    {
        return Err(LoadError::tensor(
            extra,
            "the file holds it but the manifest does not list it".to_owned(),
        ));
    }
    let mut found = Vec::new();
    for (name, shape) in wanted {
        let view = tensors
            .tensor(name)
            .map_err(|_| WeightError::Missing(name.to_owned()))?;
        if view.dtype() != Dtype::F32 {
            return Err(LoadError::tensor(
                name,
                format!("dtype {:?}, not F32", view.dtype()),
            ));
        }
        if view.shape() != shape {
            return Err(LoadError::tensor(
                name,
                format!("shape {:?}, expected {shape:?}", view.shape()),
            ));
        }
        let declared: Sha256Digest = listed
            .get(name)
            .ok_or_else(|| WeightError::Missing(name.to_owned()))?
            .sha256
            .parse()?;
        found.push((name, view, declared));
    }
    let read = parallel::map(found, |(name, view, declared)| {
        let actual = Sha256Digest::of(view.data());
        let values = (actual == declared).then(|| f32_le(view.data()));
        (name, values, declared, actual)
    });
    let mut out = BTreeMap::new();
    for (name, values, declared, actual) in read {
        let values = values.ok_or_else(|| {
            LoadError::tensor(
                name,
                format!("manifest declares sha256 {declared}, the file holds {actual}"),
            )
        })?;
        out.insert(name.to_owned(), values);
    }
    Ok(Checkpoint(out, PhantomData))
}

/// The weights of a program: one per entry of `plan`, in order, each made by `make` and checked
/// to hold the element count the program declares.
///
/// `parts` splits an entry into its recipe and the declared length; `make` gets both.
///
/// # Errors
///
/// What `make` returns, or [`LoadError::Tensor`] naming the recipe when a weight has another
/// length than the program declares.
pub fn build_weights<P, R: Debug, S>(
    plan: &[P],
    parts: impl Fn(&P) -> (&R, usize),
    mut make: impl FnMut(&R, usize) -> Result<Vec<f32>, LoadError<S>>,
) -> Result<Vec<Vec<f32>>, LoadError<S>> {
    plan.iter()
        .map(|entry| {
            let (recipe, len) = parts(entry);
            let values = make(recipe, len)?;
            if values.len() == len {
                Ok(values)
            } else {
                Err(LoadError::tensor(
                    &format!("{recipe:?}"),
                    format!("{} values, the program declares {len}", values.len()),
                ))
            }
        })
        .collect()
}

/// The re-layouts of `PyTorch` weights into the kernels' layouts that more than one family reads.
pub mod layout {
    /// `[oc][ic][taps]` as `[oc][tap][wc]`, the dense convolution kernel's layout: `wc >= ic` is
    /// the input-channel stride and the channels past `ic` are zero.
    #[must_use]
    pub fn dense_taps(w: &[f32], (oc, ic, taps): (usize, usize, usize), wc: usize) -> Vec<f32> {
        let mut out = vec![0.0; oc * taps * wc];
        for o in 0..oc {
            for c in 0..ic {
                for tap in 0..taps {
                    out[(o * taps + tap) * wc + c] = w[(o * ic + c) * taps + tap];
                }
            }
        }
        out
    }

    /// `[c][taps]` as `[tap][wc]`, the depthwise kernel's layout: the channel is the fast axis.
    #[must_use]
    pub fn depthwise_taps(w: &[f32], (c, taps): (usize, usize), wc: usize) -> Vec<f32> {
        let mut out = vec![0.0; taps * wc];
        for ch in 0..c {
            for tap in 0..taps {
                out[tap * wc + ch] = w[ch * taps + tap];
            }
        }
        out
    }

    /// `[ic][oc][2][2]` as `[phase][oc][wc]`, `phase = a * 2 + b`: a stride-2 transposed
    /// convolution as four 1 x 1 convolutions.
    #[must_use]
    pub fn transposed_phases(w: &[f32], (ic, oc): (usize, usize), wc: usize) -> Vec<f32> {
        let mut out = vec![0.0; 4 * oc * wc];
        for c in 0..ic {
            for o in 0..oc {
                for phase in 0..4 {
                    out[(phase * oc + o) * wc + c] = w[(c * oc + o) * 4 + phase];
                }
            }
        }
        out
    }

    /// `[rows][cols]` as `[cols][rows]`.
    #[must_use]
    pub fn transpose(w: &[f32], (rows, cols): (usize, usize)) -> Vec<f32> {
        (0..cols)
            .flat_map(|c| (0..rows).map(move |r| w[r * cols + c]))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// A file of `(name, dtype, shape, bytes)` and the manifest table listing each of them with
    /// the digest of its bytes.
    fn fixture(
        dir: &Path,
        tensors: &[(&str, safetensors::Dtype, Vec<usize>, Vec<u8>)],
    ) -> (std::path::PathBuf, BTreeMap<String, TensorEntry>) {
        let views: Vec<_> = tensors
            .iter()
            .map(|(n, d, s, b)| {
                (
                    (*n).to_owned(),
                    TensorView::new(*d, s.clone(), b).expect("a view"),
                )
            })
            .collect();
        let path = dir.join("model.safetensors");
        safetensors::serialize_to_file(views, None, &path).expect("a file");
        let listed = tensors
            .iter()
            .map(|(n, d, s, b)| {
                (
                    (*n).to_owned(),
                    TensorEntry {
                        shape: s.clone(),
                        precision: if *d == safetensors::Dtype::F32 {
                            "fp32"
                        } else {
                            "fp16"
                        }
                        .to_owned(),
                        sha256: Sha256Digest::of(b).to_string(),
                    },
                )
            })
            .collect();
        (path, listed)
    }

    fn f32s(
        name: &'static str,
        values: &[f32],
    ) -> (&'static str, safetensors::Dtype, Vec<usize>, Vec<u8>) {
        (
            name,
            safetensors::Dtype::F32,
            vec![values.len()],
            bytes(values),
        )
    }

    fn wanted<'a>(
        names: &'a [(&'a str, Vec<usize>)],
    ) -> impl Iterator<Item = (&'a str, &'a [usize])> {
        names.iter().map(|(n, s)| (*n, s.as_slice()))
    }

    #[test]
    fn a_verified_file_reads_back_every_tensor() {
        let dir = tempfile::tempdir().expect("a dir");
        let (path, listed) = fixture(dir.path(), &[f32s("a", &[1.0, 2.0]), f32s("b", &[3.0])]);
        let want = [("a", vec![2]), ("b", vec![1])];
        let ckpt: Checkpoint<TableError> =
            read::<TableError>(&path, &listed, wanted(&want)).expect("reads");
        assert_eq!(ckpt.get("a").expect("a"), [1.0, 2.0]);
        assert_eq!(ckpt.get("b").expect("b"), [3.0]);
    }

    #[test]
    fn a_tensor_the_checkpoint_lacks_or_miscounts_is_a_named_refusal() {
        let ckpt: Checkpoint<TableError> = [("a".to_owned(), vec![1.0, 2.0])].into_iter().collect();
        assert!(matches!(ckpt.get("z"), Err(LoadError::Tensor { name, .. }) if name == "z"));
        assert_eq!(ckpt.exact("a", 2).expect("two"), [1.0, 2.0]);
        let Err(LoadError::Tensor { reason, .. }) = ckpt.exact("a", 3) else {
            panic!("a miscount must be refused");
        };
        assert_eq!(reason, "2 values, the recipe reads 3");
        assert!(
            Checkpoint::<TableError>::from_tensors(BTreeMap::new())
                .get("a")
                .is_err()
        );
    }

    #[test]
    fn a_tensor_the_file_holds_and_the_manifest_does_not_list_is_refused() {
        let dir = tempfile::tempdir().expect("a dir");
        let (path, mut listed) = fixture(dir.path(), &[f32s("a", &[1.0]), f32s("extra", &[2.0])]);
        listed.remove("extra");
        let want = [("a", vec![1])];
        let Err(LoadError::Tensor { name, reason }) =
            read::<TableError>(&path, &listed, wanted(&want))
        else {
            panic!("an unlisted tensor must be refused");
        };
        assert_eq!(name, "extra");
        assert!(reason.contains("manifest does not list it"), "{reason}");
    }

    #[test]
    fn a_wanted_tensor_the_file_lacks_is_missing() {
        let dir = tempfile::tempdir().expect("a dir");
        let (path, mut listed) = fixture(dir.path(), &[f32s("a", &[1.0])]);
        listed.insert(
            "ghost".to_owned(),
            TensorEntry {
                shape: vec![1],
                precision: "fp32".into(),
                sha256: Sha256Digest::of(&[]).to_string(),
            },
        );
        let want = [("a", vec![1]), ("ghost", vec![1])];
        assert!(matches!(
            read::<TableError>(&path, &listed, wanted(&want)),
            Err(LoadError::File(WeightError::Missing(n))) if n == "ghost"
        ));
    }

    #[test]
    fn a_wrong_shape_or_digest_is_refused_and_names_the_tensor() {
        let dir = tempfile::tempdir().expect("a dir");
        let (path, mut listed) = fixture(dir.path(), &[f32s("a", &[1.0, 2.0])]);
        let shape = [("a", vec![3])];
        let Err(LoadError::Tensor { reason, .. }) =
            read::<TableError>(&path, &listed, wanted(&shape))
        else {
            panic!("a shape must be refused");
        };
        assert_eq!(reason, "shape [2], expected [3]");
        listed.get_mut("a").expect("a").sha256 = Sha256Digest::of(b"other").to_string();
        let right = [("a", vec![2])];
        let Err(LoadError::Tensor { reason, .. }) =
            read::<TableError>(&path, &listed, wanted(&right))
        else {
            panic!("a digest must be refused");
        };
        assert!(reason.starts_with("manifest declares sha256"), "{reason}");
    }

    /// The four copies disagreed on which check runs first when a tensor has two faults: the
    /// faces reader parsed the declared digest before the dtype. The order is dtype, shape,
    /// digest, so a tensor that is both not `F32` and listed with a malformed digest is
    /// refused for its dtype.
    #[test]
    fn the_dtype_is_checked_before_the_shape_and_the_digest() {
        let dir = tempfile::tempdir().expect("a dir");
        let half = ("a", safetensors::Dtype::F16, vec![2], vec![0u8; 4]);
        let (path, mut listed) = fixture(dir.path(), &[half]);
        listed.get_mut("a").expect("a").sha256 = "not a digest".to_owned();
        let want = [("a", vec![9])];
        let Err(LoadError::Tensor { reason, .. }) =
            read::<TableError>(&path, &listed, wanted(&want))
        else {
            panic!("a dtype must be refused");
        };
        assert!(reason.starts_with("dtype F16, not F32"), "{reason}");
    }

    #[test]
    fn a_malformed_declared_digest_is_a_file_error() {
        let dir = tempfile::tempdir().expect("a dir");
        let (path, mut listed) = fixture(dir.path(), &[f32s("a", &[1.0])]);
        listed.get_mut("a").expect("a").sha256 = "xyz".to_owned();
        let want = [("a", vec![1])];
        assert!(matches!(
            read::<TableError>(&path, &listed, wanted(&want)),
            Err(LoadError::File(WeightError::BadDigest(_)))
        ));
    }

    #[test]
    fn a_manifest_table_that_is_not_the_plan_is_refused_before_the_file_is_opened() {
        let dir = tempfile::tempdir().expect("a dir");
        let (path, listed) = fixture(dir.path(), &[f32s("a", &[1.0, 2.0])]);
        let missing = [TensorPlan::new("a", &[2]), TensorPlan::new("b", &[1])];
        assert!(matches!(
            read_plan(&dir.path().join("absent"), &listed, &missing),
            Err(LoadError::Spec(TableError::Missing(n))) if n == "b"
        ));
        assert!(matches!(
            check_table::<TableError>(&listed, &[TensorPlan::new("a", &[3])]),
            Err(TableError::Shape { .. })
        ));
        let right = [TensorPlan::new("a", &[2])];
        let ckpt: Checkpoint<TableError> = read_plan(&path, &listed, &right).expect("reads");
        assert_eq!(ckpt.get("a").expect("a"), [1.0, 2.0]);
    }

    #[test]
    fn little_endian_bytes_become_floats() {
        assert_eq!(f32_le(&bytes(&[1.5, -2.0])), [1.5, -2.0]);
        assert!(f32_le(&[1, 2, 3]).is_empty());
    }

    #[test]
    fn build_weights_checks_each_length_and_names_the_recipe() {
        fn parts(p: &(String, usize)) -> (&String, usize) {
            (&p.0, p.1)
        }
        let plan = [("one".to_owned(), 2usize), ("two".to_owned(), 3)];
        let ok = build_weights(&plan, parts, |s, len| {
            Ok::<_, LoadError<TableError>>(vec![s.len() as f32; len])
        })
        .expect("ok");
        assert_eq!(ok, [vec![3.0; 2], vec![3.0; 3]]);
        let Err(LoadError::Tensor { name, reason }) = build_weights(&plan, parts, |_, _| {
            Ok::<_, LoadError<TableError>>(vec![0.0; 1])
        }) else {
            panic!("a length must be refused");
        };
        assert_eq!(name, "\"one\"");
        assert_eq!(reason, "1 values, the program declares 2");
    }

    #[test]
    fn build_weights_stops_at_the_first_refusal() {
        fn parts(p: &usize) -> (&usize, usize) {
            (p, 1)
        }
        let plan = [1usize, 2, 3];
        let mut seen = Vec::new();
        let out = build_weights(&plan, parts, |s, _| {
            seen.push(*s);
            Err(LoadError::<TableError>::tensor("t", "no".into()))
        });
        assert!(out.is_err());
        assert_eq!(seen, [1]);
    }

    #[test]
    fn dense_taps_moves_the_taps_before_the_channels_and_zero_pads() {
        // oc = 1, ic = 2, taps = 2: [c0t0, c0t1, c1t0, c1t1] -> [t0: c0 c1 pad, t1: c0 c1 pad].
        let out = layout::dense_taps(&[1.0, 2.0, 3.0, 4.0], (1, 2, 2), 3);
        assert_eq!(out, [1.0, 3.0, 0.0, 2.0, 4.0, 0.0]);
    }

    #[test]
    fn depthwise_taps_make_the_channel_the_fast_axis() {
        // c = 2, taps = 2: [c0t0, c0t1, c1t0, c1t1] -> [t0: c0 c1 pad, t1: c0 c1 pad].
        let out = layout::depthwise_taps(&[1.0, 2.0, 3.0, 4.0], (2, 2), 3);
        assert_eq!(out, [1.0, 3.0, 0.0, 2.0, 4.0, 0.0]);
    }

    #[test]
    fn transposed_phases_put_the_phase_first() {
        // ic = 1, oc = 2: [o0p0..p3, o1p0..p3] -> [p][o][wc = 2].
        let w = [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0];
        let out = layout::transposed_phases(&w, (1, 2), 2);
        assert_eq!(
            out,
            [
                0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 11.0, 0.0, 2.0, 0.0, 12.0, 0.0, 3.0, 0.0, 13.0, 0.0
            ]
        );
    }

    #[test]
    fn transpose_swaps_rows_and_columns() {
        assert_eq!(
            layout::transpose(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3)),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }
}
