//! The vector spaces of the engine: `contracts/json/vision_spaces.json`, which is generated from
//! the product's own settings and catalogue, under the settings of this deployment. The file holds
//! the defaults only, so the variables the product reads for its encoders are read here too: a
//! vector must travel under the space of the model that made it.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use op_vision_proto::v1beta1 as pb;
use serde::Deserialize;

use super::map::Floors;
use crate::settings::Env;

const TEXT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../contracts/json/vision_spaces.json"
));

const CORE_ENCODER: &str = "OP_CORE_ENCODER";
const CROP_SIZE: &str = "PE_CROP_SIZE";
const PE_IMAGE_MODEL: &str = "PE_IMAGE_MODEL";
const PE_CROP_MODEL: &str = "PE_CROP_MODEL";
const PE_TEXT_MODEL: &str = "PE_TEXT_MODEL";
const CLIP_IMAGE_MODEL: &str = "CLIP_IMAGE_MODEL";
const CLIP_TEXT_MODEL: &str = "CLIP_TEXT_MODEL";

/// The two encoder families, as the file names them.
const PE: &str = "pe";
const MOBILECLIP: &str = "mobileclip";

/// How a picture or a box is fitted to an image tower's square.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Square {
    /// Side of the square, pixels.
    pub input_size: u32,
    /// The plan's recipe word.
    pub recipe: String,
    /// Letterbox padding value.
    pub fill: u32,
}

/// The text tower that shares an image space.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct TextTower {
    /// Served model name.
    pub model: String,
    /// Token numbers of one row.
    pub context_length: usize,
    /// The number that fills a row after the text.
    pub pad_id: i64,
    /// Whether the text is cleaned before it is turned into numbers.
    pub clean: bool,
}

/// A space of picture vectors, and of the word vectors compared with them.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ImageSpace {
    /// The space's name.
    pub space: String,
    /// The encoder family, `pe` or `mobileclip`.
    pub encoder: String,
    /// Values of one vector.
    pub dimension: i32,
    /// Whether every vector has length 1.
    pub unit_length: bool,
    /// Served name of the image tower.
    pub image_model: String,
    /// The cut of a whole picture; `None` when the space holds no such vector.
    pub frame: Option<Square>,
    /// The cut of a box; `None` when the space holds no such vector.
    pub crop: Option<Square>,
    /// The text tower of the space.
    pub text: TextTower,
}

impl ImageSpace {
    /// Whether the space holds vectors of `subject`.
    pub(super) fn holds(&self, subject: Subject) -> bool {
        match subject {
            Subject::Frame => self.frame.is_some(),
            Subject::Crop => self.crop.is_some(),
        }
    }

    /// The space as an answer states it, its vectors made by `model`.
    pub fn message(&self, model: pb::ModelRef) -> pb::VectorSpace {
        pb::VectorSpace {
            name: self.space.clone(),
            dimension: self.dimension,
            model: Some(model),
            unit_length: self.unit_length,
        }
    }
}

/// The space of face identity vectors.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct FaceSpace {
    /// The space's name.
    pub space: String,
    /// Values of one vector.
    pub dimension: i32,
    /// Whether every vector has length 1.
    pub unit_length: bool,
    /// Served name of the recogniser.
    pub image_model: String,
    /// Side of the detector's square input, pixels.
    pub input_size: u32,
}

impl FaceSpace {
    /// The space as an answer states it, its vectors made by `model`.
    pub fn message(&self, model: pb::ModelRef) -> pb::VectorSpace {
        pb::VectorSpace {
            name: self.space.clone(),
            dimension: self.dimension,
            model: Some(model),
            unit_length: self.unit_length,
        }
    }
}

/// What a picture vector is asked of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Subject {
    /// The whole picture (`EmbedImage`).
    Frame,
    /// A box of it (`EmbedBoxes`).
    Crop,
}

/// What the product sends the engine for each task when nothing is set.
#[derive(Debug, Deserialize)]
pub(super) struct Defaults {
    /// The score floors `POST /ocr` applies.
    pub(super) text_floors: Floors,
    /// Boxes sent per call of a crop encoder.
    pub(super) crop_batch: u32,
    /// The settings object of each task, as a plan writes it.
    #[serde(flatten)]
    pub(super) specs: serde_json::Map<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct File {
    default_encoder: String,
    default_crop_size: u32,
    image_spaces: Vec<ImageSpace>,
    face_space: FaceSpace,
    defaults: Defaults,
}

/// Why the engine cannot say which spaces it offers. It does not start.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SpacesError {
    /// A setting that names something the engine does not have.
    #[error("{name}={value:?} is not one of {allowed}")]
    Setting {
        /// The variable.
        name: &'static str,
        /// Its value.
        value: String,
        /// The values it may hold.
        allowed: String,
    },
    /// The embedded file is not what this engine reads: a defect of the build.
    #[error("contracts/json/vision_spaces.json: {0}")]
    File(String),
}

/// The embedded file, read once.
fn file() -> Result<&'static File, SpacesError> {
    static FILE: LazyLock<Result<File, SpacesError>> = LazyLock::new(|| read(TEXT));
    FILE.as_ref().map_err(Clone::clone)
}

fn read(text: &str) -> Result<File, SpacesError> {
    serde_json::from_str(text).map_err(|e| SpacesError::File(e.to_string()))
}

/// The default settings of each task.
///
/// # Errors
///
/// [`SpacesError::File`].
pub(super) fn defaults() -> Result<&'static Defaults, SpacesError> {
    Ok(&file()?.defaults)
}

/// The value of `allowed` that `value`, the text of the variable `name`, is.
///
/// # Errors
///
/// It is none of them.
pub(super) fn one_of<'a, T: std::fmt::Display + 'a>(
    name: &'static str,
    value: &str,
    allowed: impl IntoIterator<Item = &'a T> + Clone,
) -> Result<&'a T, SpacesError> {
    allowed
        .clone()
        .into_iter()
        .find(|word| word.to_string() == value)
        .ok_or_else(|| SpacesError::Setting {
            name,
            value: value.to_owned(),
            allowed: allowed
                .into_iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        })
}

/// The vector spaces this deployment can answer in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spaces {
    /// The image spaces, those of the deployment's core encoder first.
    image: Vec<ImageSpace>,
    face: FaceSpace,
}

impl Spaces {
    /// The spaces under the variables `lookup` answers: `OP_CORE_ENCODER`, `PE_CROP_SIZE` and the
    /// five model names (unset and empty are the same). The crop engine is built at one size, so
    /// only that size's PE crop space is offered.
    ///
    /// # Errors
    ///
    /// [`SpacesError`] for an encoder or a crop size the file does not know, or a file that cannot
    /// be read.
    pub fn from_settings(lookup: &dyn Fn(&str) -> Option<String>) -> Result<Self, SpacesError> {
        let file = file()?;
        let env = Env(lookup);
        let encoders: BTreeSet<&String> = file.image_spaces.iter().map(|s| &s.encoder).collect();
        let encoder = env
            .raw(CORE_ENCODER)
            .map_or_else(|| file.default_encoder.clone(), |v| v.to_ascii_lowercase());
        let encoder = one_of(CORE_ENCODER, &encoder, encoders.iter().copied())?;
        let sizes: BTreeSet<&u32> = file
            .image_spaces
            .iter()
            .filter(|s| s.encoder == PE)
            .filter_map(|s| s.crop.as_ref().map(|c| &c.input_size))
            .collect();
        let size = env
            .raw(CROP_SIZE)
            .unwrap_or_else(|| file.default_crop_size.to_string());
        let size = *one_of(CROP_SIZE, &size, sizes.iter().copied())?;
        let mut image: Vec<ImageSpace> = file
            .image_spaces
            .iter()
            .filter(|s| s.encoder != PE || s.crop.as_ref().is_none_or(|c| c.input_size == size))
            .cloned()
            .collect();
        for space in &mut image {
            let (image_model, text_model) = match (space.encoder.as_str(), space.crop.is_some()) {
                (PE, false) => (PE_IMAGE_MODEL, PE_TEXT_MODEL),
                (PE, true) => (PE_CROP_MODEL, PE_TEXT_MODEL),
                (MOBILECLIP, _) => (CLIP_IMAGE_MODEL, CLIP_TEXT_MODEL),
                _ => continue,
            };
            if let Some(model) = env.raw(image_model) {
                space.image_model = model;
            }
            if let Some(model) = env.raw(text_model) {
                space.text.model = model;
            }
        }
        image.sort_by_key(|s| &s.encoder != encoder);
        Ok(Self {
            image,
            face: file.face_space.clone(),
        })
    }

    /// Every image space, those of the deployment's core encoder first.
    pub fn image(&self) -> &[ImageSpace] {
        &self.image
    }

    /// The image space of this name.
    pub fn named(&self, name: &str) -> Option<&ImageSpace> {
        self.image.iter().find(|s| s.space == name)
    }

    /// What an empty space name means for `subject`: the first space of that kind whose image tower
    /// `on_start_list` knows, and with none the first space of that kind, so the caller's model
    /// checks answer for a named model.
    pub fn default_space(
        &self,
        subject: Subject,
        on_start_list: impl Fn(&str) -> bool,
    ) -> Option<&ImageSpace> {
        let holds = |space: &&ImageSpace| space.holds(subject);
        self.image
            .iter()
            .filter(holds)
            .find(|space| on_start_list(&space.image_model))
            .or_else(|| self.image.iter().find(holds))
    }

    /// The space of face identity vectors.
    pub fn face(&self) -> &FaceSpace {
        &self.face
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bad_embedded_file_is_an_error_and_not_a_panic() {
        for text in [
            "",
            "{}",
            &TEXT.replace("\"default_encoder\"", "\"encoder\""),
        ] {
            let refused = read(text).err().expect("not the file");
            assert!(matches!(refused, SpacesError::File(_)), "{refused}");
        }
        assert!(read(TEXT).is_ok());
    }
}
