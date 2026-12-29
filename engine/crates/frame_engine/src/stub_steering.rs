//! The words a photo steers the stub with (the table of the module documentation of [`super`]).

use std::time::Duration;

use super::{PipelineError, contract};

const PREFIX: &[u8] = b"stub:";
/// The conformance kit speaks to every engine in the fake engine's words
/// (`op_vision_fake/src/steer.rs`). The stub takes the hold alone, so that the kit's checks of
/// deadlines and of calls in flight hold a call here as they do on the fake; its other word,
/// `fake:corrupt`, is nothing but bytes that are no picture.
const KIT_PREFIX: &[u8] = b"fake:";
const KIT_HOLD: &[u8] = b"hold_ms=";

/// The words of a photo that steers the stub; `None` for a picture.
pub(super) fn words(image: &[u8]) -> Option<&[u8]> {
    image.strip_prefix(PREFIX).or_else(|| {
        image
            .strip_prefix(KIT_PREFIX)
            .filter(|words| words.starts_with(KIT_HOLD))
    })
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Script {
    pub(super) fail: Option<String>,
    pub(super) hold: Option<Duration>,
    pub(super) stage: Option<&'static str>,
    pub(super) status: Option<String>,
}

pub(super) fn script(image: &[u8]) -> Result<Script, PipelineError> {
    let mut out = Script::default();
    let Some(words) = words(image) else {
        return Ok(out);
    };
    let bad = |what: String| PipelineError::Engine(format!("stub photo: {what}"));
    let text = std::str::from_utf8(words).map_err(|e| bad(e.to_string()))?;
    for word in text.split(',').filter(|w| !w.is_empty()) {
        let (key, value) = word
            .split_once('=')
            .ok_or_else(|| bad(format!("{word:?} is no key=value")))?;
        match key {
            "fail" => out.fail = Some(value.to_owned()),
            "hold_ms" => {
                let ms: u64 = value
                    .parse()
                    .map_err(|_| bad(format!("hold_ms={value:?}")))?;
                out.hold = Some(Duration::from_millis(ms));
            }
            "stage" => {
                let stage = contract().stages.iter().find(|s| s.as_str() == value);
                out.stage = Some(
                    stage
                        .map(String::as_str)
                        .ok_or_else(|| bad(format!("stage={value:?}")))?,
                );
            }
            "status" => out.status = Some(value.to_owned()),
            other => return Err(bad(format!("unknown word {other:?}"))),
        }
    }
    Ok(out)
}
