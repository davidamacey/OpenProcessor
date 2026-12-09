//! The tensor table of `model.json` (`contracts/json/model_manifest_v1.json`, plan section 6.4):
//! the entries every model family reads and the check that a manifest lists exactly the tensors
//! an architecture needs. The manifest itself differs by family (a detector carries class names, a
//! vision tower a `spec` of its own); these parts do not. The same goes for reading `model.json`: the
//! file, the checks that it names a model the family builds and passed verification, and the
//! family's `spec` as its own type are shared ([`read_text`], [`parse_json`], [`ensure_built`],
//! [`ensure_verified`], [`spec_of`]); each family reports them as its own spec error.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Deserialize;
use serde::de::DeserializeOwned;

/// One tensor of the weight file.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct TensorEntry {
    /// The shape.
    pub shape: Vec<usize>,
    /// `fp32` or `fp16`.
    pub precision: String,
    /// The SHA-256 of the tensor's bytes, lower-case hex.
    pub sha256: String,
}

/// The weight file's identity.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct FileEntry {
    /// The file name, `model.safetensors`.
    pub name: String,
    /// The SHA-256 of the file.
    pub sha256: String,
}

/// What verification found.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Verification {
    /// True only when structure and every numeric check passed.
    pub passed: bool,
}

/// The first way a manifest's tensor table differs from the tensors an architecture needs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TableError {
    /// The architecture needs a tensor the manifest does not list.
    #[error("`{0}` is missing from the manifest")]
    Missing(String),
    /// The manifest lists a tensor the architecture does not use.
    #[error("`{0}` is in the manifest but the architecture does not use it")]
    Extra(String),
    /// A tensor has another shape than the architecture needs.
    #[error("`{name}` has shape {listed:?}, the architecture needs {wanted:?}")]
    Shape {
        /// The tensor.
        name: String,
        /// The manifest's shape.
        listed: Vec<usize>,
        /// The architecture's.
        wanted: Vec<usize>,
    },
    /// A tensor is not FP32.
    #[error("`{name}` is {precision}, not fp32")]
    Precision {
        /// The tensor.
        name: String,
        /// The manifest's precision.
        precision: String,
    },
}

/// Checks that `listed` is exactly the `wanted` tensors (name and shape), all FP32.
///
/// # Errors
///
/// The first [`TableError`]: a missing tensor, an extra one, a shape, a precision.
pub fn check_tensor_table<'a>(
    listed: &BTreeMap<String, TensorEntry>,
    wanted: impl IntoIterator<Item = (&'a str, &'a [usize])>,
) -> Result<(), TableError> {
    let wanted: Vec<(&str, &[usize])> = wanted.into_iter().collect();
    let names: BTreeSet<&str> = wanted.iter().map(|(name, _)| *name).collect();
    let present: BTreeSet<&str> = listed.keys().map(String::as_str).collect();
    if let Some(missing) = names.difference(&present).next() {
        return Err(TableError::Missing((*missing).to_owned()));
    }
    if let Some(extra) = present.difference(&names).next() {
        return Err(TableError::Extra((*extra).to_owned()));
    }
    for (name, shape) in wanted {
        let entry = &listed[name];
        if entry.shape != shape {
            return Err(TableError::Shape {
                name: name.to_owned(),
                listed: entry.shape.clone(),
                wanted: shape.to_vec(),
            });
        }
        if entry.precision != "fp32" {
            return Err(TableError::Precision {
                name: name.to_owned(),
                precision: entry.precision.clone(),
            });
        }
    }
    Ok(())
}

/// Why a `model.json` was refused. A family converts it into its own spec error.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ManifestError {
    /// The file is missing or is not a manifest.
    #[error("model.json: {0}")]
    Manifest(String),
    /// The manifest names a model this family does not build.
    #[error("unknown architecture `{0}`")]
    UnknownArchitecture(String),
    /// The `spec` is not the family's own spec.
    #[error("spec: {0}")]
    Spec(String),
    /// The manifest's verification did not pass.
    #[error("the manifest's verification did not pass")]
    Unverified,
}

/// The text of `folder/model.json`.
///
/// # Errors
///
/// [`ManifestError::Manifest`] naming the path when the file cannot be read.
pub fn read_text(folder: &Path) -> Result<String, ManifestError> {
    let path = folder.join("model.json");
    std::fs::read_to_string(&path)
        .map_err(|e| ManifestError::Manifest(format!("{}: {e}", path.display())))
}

/// A manifest of type `T` from its JSON text.
///
/// # Errors
///
/// [`ManifestError::Manifest`] with the parser's message for text that is not a `T`.
pub fn parse_json<T: DeserializeOwned>(text: &str) -> Result<T, ManifestError> {
    serde_json::from_str(text).map_err(|e| ManifestError::Manifest(e.to_string()))
}

/// Checks that `architecture` is one of the families' models `built`.
///
/// # Errors
///
/// [`ManifestError::UnknownArchitecture`] for any other.
pub fn ensure_built(architecture: &str, built: &[&str]) -> Result<(), ManifestError> {
    if built.contains(&architecture) {
        Ok(())
    } else {
        Err(ManifestError::UnknownArchitecture(architecture.to_owned()))
    }
}

/// Checks that the manifest's verification passed.
///
/// # Errors
///
/// [`ManifestError::Unverified`] when it did not.
pub fn ensure_verified(passed: bool) -> Result<(), ManifestError> {
    if passed {
        Ok(())
    } else {
        Err(ManifestError::Unverified)
    }
}

/// The manifest's `spec` as the family's `T`, once the manifest is known to be of `wanted`.
///
/// # Errors
///
/// [`ManifestError::UnknownArchitecture`] when `architecture` is another model;
/// [`ManifestError::Spec`] for a `spec` that is not a `T`.
pub fn spec_of<T: DeserializeOwned>(
    architecture: &str,
    wanted: &str,
    spec: &serde_json::Value,
) -> Result<T, ManifestError> {
    ensure_built(architecture, &[wanted])?;
    T::deserialize(spec).map_err(|e| ManifestError::Spec(e.to_string()))
}

/// Implements `From<`[`ManifestError`]`>` and `From<`[`TableError`]`>` for a family's spec error,
/// which has the variants `Manifest(String)`, `UnknownArchitecture(String)`, `Unverified`,
/// `Tensors(String)` and one more, named here, for a `spec` that is not the family's own.
#[macro_export]
macro_rules! spec_error_from_manifest {
    ($error:ident, $spec_variant:ident) => {
        impl From<$crate::manifest::ManifestError> for $error {
            fn from(error: $crate::manifest::ManifestError) -> Self {
                use $crate::manifest::ManifestError as E;
                match error {
                    E::Manifest(m) => Self::Manifest(m),
                    E::UnknownArchitecture(a) => Self::UnknownArchitecture(a),
                    E::Spec(m) => Self::$spec_variant(m),
                    E::Unverified => Self::Unverified,
                }
            }
        }

        impl From<$crate::manifest::TableError> for $error {
            fn from(error: $crate::manifest::TableError) -> Self {
                Self::Tensors(error.to_string())
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    enum FamilyError {
        Manifest(String),
        UnknownArchitecture(String),
        Live(String),
        Unverified,
        Tensors(String),
    }

    spec_error_from_manifest!(FamilyError, Live);

    #[test]
    fn a_family_error_is_made_from_the_shared_ones_by_the_macro() {
        use FamilyError as F;
        assert_eq!(
            F::from(ManifestError::Manifest("m".into())),
            F::Manifest("m".into())
        );
        assert_eq!(
            F::from(ManifestError::UnknownArchitecture("a".into())),
            F::UnknownArchitecture("a".into())
        );
        assert_eq!(
            F::from(ManifestError::Spec("s".into())),
            F::Live("s".into())
        );
        assert_eq!(F::from(ManifestError::Unverified), F::Unverified);
        let table = TableError::Missing("w".into());
        assert_eq!(F::from(table.clone()), F::Tensors(table.to_string()));
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct Spec {
        width: usize,
    }

    #[test]
    fn a_missing_model_json_names_the_path() {
        let dir = tempfile::tempdir().expect("a dir");
        let Err(ManifestError::Manifest(message)) = read_text(dir.path()) else {
            panic!("a missing file must be refused");
        };
        assert!(message.starts_with(&dir.path().join("model.json").display().to_string()));
    }

    #[test]
    fn model_json_text_is_read_whole() {
        let dir = tempfile::tempdir().expect("a dir");
        std::fs::write(dir.path().join("model.json"), "{\"a\": 1}").expect("written");
        assert_eq!(read_text(dir.path()).expect("read"), "{\"a\": 1}");
    }

    #[test]
    fn text_that_is_not_the_manifest_is_a_manifest_error() {
        assert_eq!(parse_json::<Spec>("{\"width\": 3}"), Ok(Spec { width: 3 }));
        assert!(matches!(
            parse_json::<Spec>("{\"width\": \"x\"}"),
            Err(ManifestError::Manifest(_))
        ));
    }

    #[test]
    fn only_the_models_a_family_builds_are_accepted() {
        assert_eq!(ensure_built("pe", &["pe", "cct"]), Ok(()));
        assert_eq!(
            ensure_built("yolo", &["pe", "cct"]),
            Err(ManifestError::UnknownArchitecture("yolo".to_owned()))
        );
        assert_eq!(ensure_verified(true), Ok(()));
        assert_eq!(ensure_verified(false), Err(ManifestError::Unverified));
    }

    #[test]
    fn a_spec_is_read_as_the_families_own_type_only_for_its_architecture() {
        let spec = serde_json::json!({"width": 7});
        assert_eq!(spec_of::<Spec>("pe", "pe", &spec), Ok(Spec { width: 7 }));
        assert_eq!(
            spec_of::<Spec>("cct", "pe", &spec),
            Err(ManifestError::UnknownArchitecture("cct".to_owned()))
        );
        assert!(matches!(
            spec_of::<Spec>("pe", "pe", &serde_json::json!({"width": "x"})),
            Err(ManifestError::Spec(_))
        ));
    }

    /// The families disagreed on which refusal wins for a manifest that is both of another model
    /// and unverified: faces reported the verification, the others the architecture. A manifest of
    /// a model the family does not build is refused as that first, whatever its verification says.
    #[test]
    fn a_model_the_family_does_not_build_is_refused_before_its_verification_is_read() {
        let built = ["scrfd"];
        let both = ensure_built("yolo", &built).and_then(|()| ensure_verified(false));
        assert_eq!(
            both,
            Err(ManifestError::UnknownArchitecture("yolo".to_owned()))
        );
    }
}
