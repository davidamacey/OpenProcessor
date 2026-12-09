//! The MobileCLIP2-S2 image tower and the two text towers as families of the in-process path
//! (card P4.4): wiring only, refusing until the lowering and the registry wiring exist.
//!
//! [`ClipBuilder`] reads a converted model's manifest, names which tower it is and checks its
//! spec (`vit_rs::mobileclip::MciSpec`, `vit_rs::text::TextSpec`), then refuses to build with a
//! typed error naming what is missing. It does not implement [`gpu_runtime::ModelBuilder`] yet:
//! that trait's `scratch_bytes` is the memory plan of a lowered program, and `vit_rs` has the
//! reference forward of these towers but not their lowering to a `gpu_nn` program (the steps they
//! need that `gpu_nn` lacks are listed in `vit_rs/README.md`). The frame engine keeps calling the
//! model server for `mobileclip2_s2_image_encoder`, `mobileclip2_s2_text_encoder` and
//! `pe_text_encoder`; there is no silent fallback to another path.

use vit_rs::SpecError;
use vit_rs::manifest::Manifest;
use vit_rs::mobileclip::MciSpec;
use vit_rs::text::TextSpec;

/// Why a CLIP-family model is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ClipError {
    /// The manifest or its spec is not a tower this build knows.
    #[error("clip manifest: {0}")]
    Spec(#[from] SpecError),
    /// The tower has a reference forward but no lowering to a device program yet.
    #[error(
        "the {0} tower is not lowered to a device program yet (vit_rs has its reference forward); \
         its model stays on the model server"
    )]
    NotLowered(&'static str),
}

/// Which tower a manifest describes, with its checked spec.
#[derive(Debug, Clone, PartialEq)]
pub enum Tower {
    /// The MobileCLIP2-S2 image tower.
    Image(Box<MciSpec>),
    /// A text tower (MobileCLIP2-S2's or PE-Core's).
    Text(Box<TextSpec>),
}

/// Reads a CLIP-family manifest; building is refused until the lowering exists.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipBuilder {
    tower: Tower,
}

impl ClipBuilder {
    /// A builder of the tower `manifest` describes.
    ///
    /// # Errors
    ///
    /// [`ClipError::Spec`] when the manifest is neither a MobileCLIP image tower nor a text tower,
    /// or its spec is one this build does not take.
    pub fn new(manifest: &Manifest) -> Result<Self, ClipError> {
        let tower = match manifest.architecture.as_str() {
            "mobileclip" => Tower::Image(Box::new(MciSpec::from_manifest(manifest)?)),
            "clip_text" => Tower::Text(Box::new(TextSpec::from_manifest(manifest)?)),
            other => return Err(SpecError::UnknownArchitecture(other.to_owned()).into()),
        };
        Ok(Self { tower })
    }

    /// The tower and its spec.
    #[must_use]
    pub fn tower(&self) -> &Tower {
        &self.tower
    }

    /// Builds the model.
    ///
    /// # Errors
    ///
    /// Always [`ClipError::NotLowered`], naming the tower.
    pub fn build(&self) -> Result<(), ClipError> {
        Err(ClipError::NotLowered(match self.tower {
            Tower::Image(_) => "MobileCLIP image",
            Tower::Text(_) => "CLIP text",
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Manifest {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vit_rs/tests/fixtures")
            .join(name);
        Manifest::read(&dir).expect("the fixture's model.json")
    }

    #[test]
    fn each_tower_is_named_and_its_build_is_refused_by_name() {
        for (folder, is_image, named) in [
            ("tiny_mci", true, "MobileCLIP image"),
            ("tiny_mc_text", false, "CLIP text"),
            ("tiny_pe_text", false, "CLIP text"),
        ] {
            let builder = ClipBuilder::new(&fixture(folder)).expect("a tower");
            assert_eq!(
                matches!(builder.tower(), Tower::Image(_)),
                is_image,
                "{folder}"
            );
            let error = builder.build().expect_err("not lowered");
            assert_eq!(error, ClipError::NotLowered(named));
            assert!(error.to_string().contains("model server"), "{error}");
        }
    }

    #[test]
    fn a_pe_image_manifest_is_not_a_clip_tower() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vit_rs/tests/fixtures/tiny_pe");
        let manifest = Manifest::read(&dir).expect("the PE fixture");
        assert!(matches!(
            ClipBuilder::new(&manifest),
            Err(ClipError::Spec(SpecError::UnknownArchitecture(n))) if n == "pe"
        ));
    }
}
