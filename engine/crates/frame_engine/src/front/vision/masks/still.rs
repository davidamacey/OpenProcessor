//! One call of `SegmentPrompt` on one picture. Everything that can be refused is refused before the photo
//! is decoded, in the order of plan 38: the message's own rules, the mount, the engine, the task, the
//! names, the segmenter, the places. Then the photo through the pipeline for its square alone, and the
//! segmenter, both under the call's one deadline. A caller that goes away drops the call, and with it
//! what is asked of the segmenter.

use std::sync::Arc;
use std::time::Instant;

use op_vision_proto::limits::{MAX_CANDIDATES, MAX_MASK_SIDE};
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1 as pb;
use op_vision_server::clients::Caller;
use op_vision_server::refusal::Refusal;

use super::{MaskAsk, MaskDesk, MaskPrompt, MaskState, answer};
use crate::front::State;
use crate::front::vision::call::{self, awake};
use crate::front::vision::map::photo_refusal;
use crate::front::vision::{Vision, source};
use crate::pipeline::{ImageInput, Photo, PhotoError, Pipeline, RequestState};

/// The least score of words that state none: the model keeps nothing below it.
const WORDS_SCORE_MIN: f32 = 0.5;
/// The stage a call is in while the segmenter has it.
const SEGMENTER_STAGE: &str = "segmenter";

/// The answer to `request`.
///
/// # Errors
///
/// The first reason not to answer.
pub(in crate::front::vision) async fn segment_prompt<P: Pipeline>(
    (state, vision): (&State<P>, &Vision),
    desk: Option<&MaskDesk>,
    caller: Caller,
    request: pb::SegmentPromptRequest,
    shared: Arc<RequestState>,
) -> Result<pb::SegmentPromptResponse, Refusal> {
    let pb::SegmentPromptRequest {
        client_ref,
        image,
        prompts,
        want_outlines,
        want_masks,
        model,
    } = request;
    let boxed = prompts.iter().position(|prompt| prompt.r#box.is_some());
    let prompts = wanted(prompts)?;
    let image = source::of(image, &caller, &*state.pipeline)?;
    awake(state)?;
    let desk = desk.ok_or_else(|| Refusal::new(Reason::TaskDisabled))?;
    let model = judged(desk.state(), &model, boxed)?;
    let class = shared.turn().class;
    let _place = desk.place(class)?;
    let longest = if want_masks { MAX_MASK_SIDE } else { u32::MAX };
    let square = square_of(state, image, longest, &shared).await?;
    shared.enter(SEGMENTER_STAGE);
    let ask = MaskAsk {
        square: square.rgb,
        display: fitted(square.display),
        prompts: prompts.clone(),
        want_runs: want_masks,
        want_outlines,
        within: shared
            .clock
            .deadline
            .saturating_duration_since(Instant::now()),
        class,
    };
    let display = ask.display;
    let results = desk.masks.shapes(ask).await?;
    let asked = answer::Asked {
        client_ref,
        model,
        prompts,
        picture: square.display,
        masks: want_masks.then_some(display),
        most_bytes: vision.limits.max_message_bytes,
    };
    answer::respond(asked, results)
}

/// The prompts as what makes the masks takes them: each is words or a shape, with its defaults.
fn wanted(prompts: Vec<pb::Prompt>) -> Result<Vec<MaskPrompt>, Refusal> {
    let malformed = |field: &str| Refusal::new(Reason::RequestMalformed).field(field);
    if prompts.is_empty() {
        return Err(malformed("prompts"));
    }
    let kind = |prompt: pb::Prompt| {
        let shape = !prompt.include.is_empty() || prompt.r#box.is_some();
        // words with no shape and no point beside them, or a shape and no words
        if prompt.text.is_empty() != shape || (!shape && !prompt.exclude.is_empty()) {
            return Err(malformed("prompts.text"));
        }
        Ok(if shape {
            MaskPrompt::Shape {
                include: prompt.include,
                exclude: prompt.exclude,
                score_min: prompt.score_min.unwrap_or(0.0),
            }
        } else {
            let most = prompt.max_candidates.and_then(|n| u32::try_from(n).ok());
            MaskPrompt::Words {
                text: prompt.text,
                most: most.unwrap_or(MAX_CANDIDATES as u32),
                score_min: prompt.score_min.unwrap_or(WORDS_SCORE_MIN),
            }
        })
    };
    prompts.into_iter().map(kind).collect()
}

/// The names of the call against what is served, then whether it is served now: the model's name. A name
/// is judged once the segmenter has said its own. No model takes a box, so the `boxed` prompt refuses
/// the call.
fn judged(now: MaskState, named: &str, boxed: Option<usize>) -> Result<String, Refusal> {
    let served = now.model();
    if let Some(served) = served
        && !named.is_empty()
        && named != served
    {
        let unknown = Refusal::new(Reason::ModelUnknown).field("model");
        return Err(unknown.saying(format!("the models served are: {served}")));
    }
    if let Some(at) = boxed {
        let refusal = Refusal::new(Reason::PromptNotSupported).field(&format!("prompts[{at}].box"));
        let who = served.map_or_else(String::new, |served| format!(" {served}"));
        let why = format!("the model{who} takes points and words, not a box");
        return Err(refusal.saying(why));
    }
    match now.refusal() {
        Some(refusal) => Err(refusal),
        None => Ok(served.unwrap_or_default().to_owned()),
    }
}

/// The displayed picture of `image` as a square, its longest side at most `longest`, in a place in flight
/// that is given back before the segmenter is asked.
async fn square_of<P: Pipeline>(
    state: &State<P>,
    image: ImageInput,
    longest: u32,
    shared: &Arc<RequestState>,
) -> Result<crate::branches::square::Square, Refusal> {
    let _permit = call::admit(state, shared)?;
    let photo = Photo {
        image,
        plan: crate::branches::square::alone(longest),
        boxes: None,
        derived: None,
        request: Arc::clone(shared),
    };
    let square = state.pipeline.square(photo).await;
    square.map_err(|why| match why {
        PhotoError::Refused(status) => {
            let reason = photo_refusal(&status).unwrap_or(Reason::EngineFault);
            Refusal::new(reason).field("image")
        }
        PhotoError::Failed(failure) => call::refused(state, &failure),
    })
}

/// `size` shrunk, if it must be, so that no side is above the largest of a mask. Boxes and outlines are
/// in shares of the picture, so only a call that wants no run length is answered for another size.
fn fitted((width, height): (u32, u32)) -> (u32, u32) {
    let longest = width.max(height);
    if longest <= MAX_MASK_SIDE {
        return (width, height);
    }
    let side = |side: u32| {
        let fitted = u64::from(side) * u64::from(MAX_MASK_SIDE) / u64::from(longest);
        u32::try_from(fitted).map_or(MAX_MASK_SIDE, |side| side.max(1))
    };
    (side(width), side(height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_above_the_largest_mask_keeps_its_shape_and_fits() {
        assert_eq!(fitted((4000, 3000)), (4000, 3000));
        assert_eq!(fitted((16_384, 1)), (16_384, 1));
        assert_eq!(fitted((32_768, 100)), (16_384, 50));
        assert_eq!(fitted((10, 40_000)), (4, 16_384));
        assert_eq!(fitted((1, 1_000_000)), (1, 16_384));
    }
}
