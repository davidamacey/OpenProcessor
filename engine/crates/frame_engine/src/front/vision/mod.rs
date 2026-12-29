//! The task layer of the engine, `op.vision.v1beta1` (plan 38): a photo and a task in, typed results
//! out. It adds no second way to run a photo: a call becomes the plan the product would send and goes
//! through the same pipeline, cap and turn as `ModelInfer`.
//!
//! | Module | Concern |
//! |---|---|
//! | `service` | the methods, their bounds and their log line |
//! | `call` | one call: the order of the checks, the cap, the deadline, the photo |
//! | `batch` | a call over a list of pictures: `Text`, the pictures of `Score` |
//! | `words_calls` | a call over words: `EmbedText`, `Score` |
//! | [`clips`] | `AnalyzeVideo`: a clip in, its frames out |
//! | [`masks`] | `SegmentPrompt`: a photo and prompts in, masks out, from the segmenter |
//! | `tasks` | what a call asks for, and which of it cannot run |
//! | `source` | the picture: bytes, or a file under the caller's mounts |
//! | `models` | the models a call names, loaded on demand |
//! | [`plan`] | the plan the engine runs |
//! | `plates` | the number plates: their settings, what a call asks, their result |
//! | `answer` | the engine's answer to the results of the tasks |
//! | `capabilities` | the table of the built tasks, and what is served now |
//! | [`spaces`] | the vector spaces this engine offers |
//! | [`labels`] | a model's class names and revision, from its manifest |
//! | [`map`] | tensors to messages |
//! | [`words`] | a text to the token numbers of a text tower |

mod answer;
mod batch;
mod call;
mod capabilities;
pub mod clips;
pub mod labels;
pub mod map;
pub mod masks;
mod models;
pub mod plan;
mod plates;
mod service;
mod source;
pub mod spaces;
mod tasks;
pub mod words;
mod words_calls;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

use op_vision_proto::v1beta1::Limits;

use self::plan::{Templates, VisionError};
pub(super) use self::service::VisionFront;
use self::spaces::{ImageSpace, Spaces, SpacesError, Subject, one_of};
use self::words::Words;
use crate::settings::{Env, Settings};

/// The switch of the product's faces.
const FACES_ENABLED: &str = "OP_FACES_ENABLED";
/// The deployment's ceiling of plate text (`src/config/plate_text.py`).
const PLATE_TEXT_MAX_MODE: &str = "OP_PLATE_TEXT_MAX_MODE";
/// Its two values: no plate is read, and the reading as text, which is the default.
const PLATES_OFF: &str = "off";
const PLATES_RAW: &str = "raw";

/// What the task layer of this deployment answers with, read once at the start.
#[derive(Debug)]
pub struct Vision {
    spaces: Spaces,
    templates: Templates,
    /// The tokenizer of the text towers.
    words: Arc<Words>,
    faces_on: bool,
    plates_on: bool,
    /// Whether the engine takes clips.
    clips_on: bool,
    /// The address of the segmenter; `None` where this engine answers no prompt.
    segmenter: Option<String>,
    /// The model repository, for the manifests.
    model_dir: Option<PathBuf>,
    /// The models the engine loads at its start.
    start_list: BTreeSet<String>,
    limits: Limits,
}

impl Vision {
    /// The task layer under `settings`, its models under the variables the product names them by, which
    /// `lookup` answers.
    ///
    /// # Errors
    ///
    /// A variable that names an encoder, a crop size, a mode or a switch position the engine does not
    /// know, or a built-in tokenizer that does not load.
    pub fn from_settings(
        settings: &Settings,
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<Self, VisionError> {
        let vision = Self {
            spaces: Spaces::from_settings(lookup)?,
            templates: Templates::from_settings(lookup)?,
            words: Arc::new(Words::load().map_err(|e| {
                let why = std::error::Error::source(&e);
                let why = why.map_or_else(String::new, |why| format!(": {why}"));
                VisionError::Words(format!("{e}{why}"))
            })?),
            faces_on: Env(lookup).boolean(FACES_ENABLED, true)?,
            plates_on: plates_on(lookup)?,
            clips_on: clips::settings::on(lookup)?,
            segmenter: masks::address(lookup)?,
            model_dir: settings.native.model_dir.clone(),
            start_list: settings.native.preload.iter().cloned().collect(),
            limits: capabilities::limits(settings),
        };
        vision.say();
        Ok(vision)
    }

    /// One line at the start: a deployment whose settings did not reach the engine shows here.
    fn say(&self) {
        let spaces: Vec<String> = self
            .spaces
            .image()
            .iter()
            .map(|space| format!("{} ({})", space.space, space.image_model))
            .collect();
        tracing::info!(
            "task layer: image spaces {}; detector {}; pose {}; text {} and {}; plates {}, {} and {}; faces {}; segmenter {}",
            spaces.join(", "),
            self.templates.detector.model,
            self.templates.pose.model,
            self.templates.ocr.detector,
            self.templates.ocr.recogniser,
            if self.plates_on { "on" } else { "off" },
            self.templates.plates.detector.model,
            self.templates.plates.reader.model,
            if self.faces_on { "on" } else { "off" },
            self.segmenter.as_deref().unwrap_or("none")
        );
    }

    /// The address of the segmenter, where this engine has one.
    #[must_use]
    pub fn segmenter(&self) -> Option<&str> {
        self.segmenter.as_deref()
    }

    /// The texts the task layer has turned into token numbers.
    #[cfg(feature = "test-support")]
    pub fn texts_tokenized(&self) -> usize {
        self.words.read()
    }

    /// The space a call that names none gets.
    fn default_space(&self, subject: Subject) -> Option<&ImageSpace> {
        let listed = |model: &str| self.start_list.contains(model);
        self.spaces.default_space(subject, listed)
    }
}

/// Whether the deployment lets a plate be read.
fn plates_on(lookup: &dyn Fn(&str) -> Option<String>) -> Result<bool, SpacesError> {
    let mode = Env(lookup).raw(PLATE_TEXT_MAX_MODE);
    let mode = mode.map_or_else(|| PLATES_RAW.to_owned(), |v| v.to_ascii_lowercase());
    let mode = one_of(PLATE_TEXT_MAX_MODE, &mode, &[PLATES_OFF, PLATES_RAW])?;
    Ok(*mode == PLATES_RAW)
}
