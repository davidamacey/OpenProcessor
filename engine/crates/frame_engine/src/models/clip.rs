//! The MobileCLIP2-S2 image tower and the two text towers as families of the in-process path
//! (card P4.4, wired by P2.4): behind the existing [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`ClipBuilder`] reads a converted model's manifest, names which tower it is, checks its spec
//! (`vit_rs::mobileclip::MciSpec`, `vit_rs::text::TextSpec`) and lowers it for the memory plan of
//! the session's arena. The wired session is [`vit_rs::clip::DeviceSession`]: the image tower reads
//! the photo path's region slices ([`super::rows::EmbedForward`], `image_embeddings`); a text
//! tower reads the request's token ids from the host copy of the call's input ([`TextForward`],
//! `text_embeddings`), because the ids are INT64 on the wire and INT32 on the card.

use gpu_nn::net::Program;
use gpu_nn::net::cuda::session_arena_bytes;
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{DeviceBackend, Fault};
use vit_rs::SpecError;
use vit_rs::manifest::Manifest;
use vit_rs::mobileclip::{self, MciSpec};
use vit_rs::text::{self, TextSpec};

use super::job::{InferJob, Outputs};
use super::wired::{Forward, SessionPlan, WiredBuilder, Wiring, dim, fault, fp32, split_rows};

/// The name of the text towers' output.
pub const TEXT_OUTPUT: &str = "text_embeddings";
/// The name of the image tower's output.
pub const IMAGE_OUTPUT: &str = "image_embeddings";

/// Why a CLIP-family model is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ClipError {
    /// The manifest or its spec is not a tower this build knows, or the tower cannot be lowered.
    #[error("clip manifest: {0}")]
    Spec(#[from] SpecError),
}

/// Which tower a manifest describes, with its checked spec.
#[derive(Debug, Clone, PartialEq)]
pub enum Tower {
    /// The MobileCLIP2-S2 image tower.
    Image(Box<MciSpec>),
    /// A text tower (MobileCLIP2-S2's or PE-Core's).
    Text(Box<TextSpec>),
}

/// The memory plan of one tower's session (at the precision it is built at) and which tower it is.
pub struct ClipPlan {
    tower: Tower,
    program: Program,
    precision: Precision,
}

impl ClipPlan {
    /// The tower and its spec.
    #[must_use]
    pub fn tower(&self) -> &Tower {
        &self.tower
    }
}

impl SessionPlan for ClipPlan {
    fn arena_bytes(&self, max_batch: u32) -> Result<u64, String> {
        session_arena_bytes(
            &self.program,
            self.precision == Precision::Fp16,
            max_batch as usize,
        )
        .map_err(|e| e.to_string())
    }
}

/// Builds one CLIP-family tower.
pub type ClipBuilder<D> = WiredBuilder<D, ClipPlan>;

impl<D: DeviceBackend> ClipBuilder<D> {
    /// A builder of the tower `manifest` describes. The image tower's arena is planned at
    /// `image_precision`, the precision its session is built at; a text tower has no FP16 session and
    /// is planned at FP32 whatever it says. A text tower is lowered for its full context (the most
    /// tokens a row can have, which bounds the scratch of a shorter one).
    ///
    /// # Errors
    ///
    /// [`ClipError::Spec`] when the manifest is neither a MobileCLIP image tower nor a text tower,
    /// its spec is one this build does not take, or the tower cannot be lowered.
    pub fn new(
        manifest: &Manifest,
        wiring: Wiring<D>,
        image_precision: Precision,
    ) -> Result<Self, ClipError> {
        let (tower, program) = match manifest.architecture.as_str() {
            "mobileclip" => {
                let spec = MciSpec::from_manifest(manifest)?;
                let lowered = mobileclip::lower(&spec, manifest, &mobileclip::Stop::Embedding)?;
                (Tower::Image(Box::new(spec)), lowered.program)
            }
            "clip_text" => {
                let spec = TextSpec::from_manifest(manifest)?;
                let lowered = text::lower(&spec, spec.context_length, text::Stop::Embedding)?;
                (Tower::Text(Box::new(spec)), lowered.program)
            }
            other => return Err(SpecError::UnknownArchitecture(other.to_owned()).into()),
        };
        let precision = match tower {
            Tower::Image(_) => image_precision,
            Tower::Text(_) => Precision::Fp32,
        };
        Ok(Self::with_plan(
            ClipPlan {
                tower,
                program,
                precision,
            },
            wiring,
        ))
    }
}

/// A text tower's session: `batch` rows of token ids in, one embedding per row out.
pub trait TextRun: Send + 'static {
    /// The embeddings of `batch` rows of `ids` (`[batch][context]`), `[batch][width]`.
    ///
    /// # Errors
    ///
    /// The session's failure, as the runtime's [`Fault`].
    fn embed(&mut self, batch: usize, ids: &[i32]) -> Result<Vec<f32>, Fault>;
}

impl TextRun for vit_rs::clip::DeviceSession {
    fn embed(&mut self, batch: usize, ids: &[i32]) -> Result<Vec<f32>, Fault> {
        self.run_text(batch, ids).map_err(|e| fault(&e))
    }
}

impl TextRun for Box<dyn TextRun> {
    fn embed(&mut self, batch: usize, ids: &[i32]) -> Result<Vec<f32>, Fault> {
        (**self).embed(batch, ids)
    }
}

/// The forward pass of a text tower. A row is padded with zeros to the tower's context: the
/// towers are causal and pool at the end-of-text token, the highest id, so the padding after it
/// changes nothing.
pub struct TextForward<R: TextRun> {
    run: R,
    context: usize,
}

impl<R: TextRun> TextForward<R> {
    /// The forward pass over `run`, a tower of `context` tokens per row.
    pub fn new(run: R, context: usize) -> Self {
        Self { run, context }
    }
}

impl<R: TextRun> Forward for TextForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let mut ids = Vec::new();
        let mut rows = Vec::with_capacity(jobs.len());
        for job in jobs {
            let input = job
                .inputs
                .first()
                .ok_or_else(|| Fault::Failed("a text call with no input".into()))?;
            let host = input
                .host
                .as_ref()
                .ok_or_else(|| Fault::Failed("a text call without its token ids".into()))?;
            let (n, len) = match input.shape.as_slice() {
                [n, len] => (
                    usize::try_from(*n).unwrap_or(0),
                    usize::try_from(*len).unwrap_or(0),
                ),
                other => return Err(Fault::Failed(format!("text tokens of shape {other:?}"))),
            };
            if input.datatype != "INT64"
                || len == 0
                || len > self.context
                || host.len() != n * len * 8
            {
                return Err(Fault::Failed(format!(
                    "{n} rows of {len} {} tokens for a tower of {} tokens",
                    input.datatype, self.context
                )));
            }
            for row in host.chunks(len * 8) {
                for token in row.chunks(8) {
                    let id = i64::from_le_bytes(token.try_into().unwrap_or_default());
                    ids.push(i32::try_from(id).map_err(|_| {
                        Fault::Failed(format!("token id {id} does not fit the tower"))
                    })?);
                }
                ids.resize(ids.len() + (self.context - len), 0);
            }
            rows.push(n);
        }
        let batch: usize = rows.iter().sum();
        let out = self.run.embed(batch, &ids)?;
        if batch == 0 || !out.len().is_multiple_of(batch) {
            return Err(Fault::Failed(format!(
                "{} embedding values for {batch} rows",
                out.len()
            )));
        }
        let width = out.len() / batch;
        Ok(split_rows(&out, &rows, width)?
            .into_iter()
            .zip(&rows)
            .map(|(part, &n)| vec![fp32(TEXT_OUTPUT, vec![dim(n), dim(width)], part)])
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::wired::test_support::{assert_arena_follows_plan, wiring};

    fn fixture(name: &str) -> Manifest {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vit_rs/tests/fixtures")
            .join(name);
        Manifest::read(&dir).expect("the fixture's model.json")
    }

    #[test]
    fn each_tower_is_named_and_lowered() {
        for (folder, is_image) in [
            ("tiny_mci", true),
            ("tiny_mc_text", false),
            ("tiny_pe_text", false),
        ] {
            let builder =
                ClipBuilder::new(&fixture(folder), wiring(4), Precision::Fp32).expect("a tower");
            assert_eq!(
                matches!(builder.plan().tower(), Tower::Image(_)),
                is_image,
                "{folder}"
            );
        }
    }

    #[test]
    fn the_arena_of_each_tower_is_its_memory_plan_and_grows_with_the_batch() {
        for folder in ["tiny_mci", "tiny_mc_text", "tiny_pe_text"] {
            let builder =
                ClipBuilder::new(&fixture(folder), wiring(4), Precision::Fp32).expect("a tower");
            assert_arena_follows_plan(folder, &builder, |batch| {
                vit_rs::plan::arena(&builder.plan().program, batch)
                    .expect("a plan")
                    .total_bytes
            });
        }
    }

    #[test]
    fn the_image_tower_is_leased_at_its_precision_and_a_text_tower_at_fp32() {
        for (folder, is_image) in [
            ("tiny_mci", true),
            ("tiny_mc_text", false),
            ("tiny_pe_text", false),
        ] {
            let at = |precision| {
                ClipBuilder::new(&fixture(folder), wiring(4), precision).expect("a tower")
            };
            let (fp16, fp32) = (at(Precision::Fp16), at(Precision::Fp32));
            let bytes = |b: &ClipBuilder<_>| b.session_bytes().expect("a plan");
            let program = &fp16.plan().program;
            let want = session_arena_bytes(program, is_image, 4).expect("a plan");
            assert_eq!(bytes(&fp16), want, "{folder}");
            assert_eq!(
                bytes(&fp32),
                session_arena_bytes(program, false, 4).expect("an FP32 plan"),
                "{folder}"
            );
            assert_eq!(bytes(&fp16) < bytes(&fp32), is_image, "{folder}");
        }
    }

    #[test]
    fn a_pe_image_manifest_is_not_a_clip_tower() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vit_rs/tests/fixtures/tiny_pe");
        let manifest = Manifest::read(&dir).expect("the PE fixture");
        assert!(matches!(
            ClipBuilder::new(&manifest, wiring(4), Precision::Fp32),
            Err(ClipError::Spec(SpecError::UnknownArchitecture(n))) if n == "pe"
        ));
    }
}
