//! The answer of `SegmentPrompt`, held to the contract whatever made the masks: a result for every
//! prompt, one object at most for a shape and none below its score, masks of the displayed picture, and
//! the size rules. A prompt that would pass one of them fails alone.

use op_vision_proto::limits::{MAX_ANSWER_MASK_RUNS, MAX_MASK_RUNS};
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1 as pb;
use op_vision_server::refusal::{Refusal, item_status};
use prost::Message;

use super::MaskPrompt;

/// The part of the message kept for what is not a result.
const BESIDE_RESULTS: usize = 64 * 1024;

/// What the call asked, as the answer needs it.
pub(super) struct Asked {
    pub(super) client_ref: String,
    pub(super) model: String,
    pub(super) prompts: Vec<MaskPrompt>,
    /// The displayed picture's width and height.
    pub(super) picture: (u32, u32),
    /// The size every mask must have; `None` where no mask is wanted.
    pub(super) masks: Option<(u32, u32)>,
    /// The largest message of the task layer.
    pub(super) most_bytes: i64,
}

/// What the results of an answer add up to.
#[derive(Default)]
struct Held {
    runs: usize,
    bytes: usize,
}

fn fault() -> Refusal {
    Refusal::new(Reason::EngineFault)
}

/// `results` as the answer of `asked`.
///
/// # Errors
///
/// [`Reason::EngineFault`] for results that are not of this call: not one for each prompt, or a mask of
/// another size.
pub(super) fn respond(
    asked: Asked,
    results: Vec<pb::PromptResult>,
) -> Result<pb::SegmentPromptResponse, Refusal> {
    if results.len() != asked.prompts.len() {
        return Err(fault());
    }
    let most = usize::try_from(asked.most_bytes).unwrap_or(0);
    let most = most.saturating_sub(BESIDE_RESULTS);
    let mut held = Held::default();
    let results = asked
        .prompts
        .iter()
        .zip(results)
        .map(|(prompt, result)| {
            let result = chosen(prompt, result);
            let runs = measured(&result, asked.masks)?;
            let bytes = result.encoded_len();
            let fits = runs.is_some_and(|runs| {
                held.runs + runs <= MAX_ANSWER_MASK_RUNS && held.bytes + bytes <= most
            });
            Ok(if fits {
                held.runs += runs.unwrap_or(0);
                held.bytes += bytes;
                result
            } else {
                pb::PromptResult {
                    candidates: Vec::new(),
                    status: Some(item_status(Some(Reason::MessageTooLarge), None)),
                }
            })
        })
        .collect::<Result<_, Refusal>>()?;
    let side = |side: u32| i32::try_from(side).map_err(|_| fault());
    Ok(pb::SegmentPromptResponse {
        client_ref: asked.client_ref,
        image: Some(pb::ImageInfo {
            width_px: side(asked.picture.0)?,
            height_px: side(asked.picture.1)?,
        }),
        model: Some(pb::ModelRef {
            name: asked.model,
            // the segmenter states none
            revision: String::new(),
        }),
        results,
    })
}

/// The candidates `prompt` asked for: a shape is one object, and none below its score.
fn chosen(prompt: &MaskPrompt, mut result: pb::PromptResult) -> pb::PromptResult {
    match prompt {
        MaskPrompt::Words { most, .. } => {
            result.candidates.truncate(*most as usize);
        }
        MaskPrompt::Shape { score_min, .. } => {
            result.candidates.retain(|found| found.score >= *score_min);
            result.candidates.truncate(1);
        }
    }
    result
}

/// The runs of the masks of `result`; `None` where one mask alone is above the most a mask has.
fn measured(
    result: &pb::PromptResult,
    masks: Option<(u32, u32)>,
) -> Result<Option<usize>, Refusal> {
    let mut runs = 0;
    let mut fits = true;
    let Some((width, height)) = masks else {
        return Ok(Some(0));
    };
    for found in &result.candidates {
        let mask = found.mask.as_ref().ok_or_else(fault)?;
        let of = |side: i32| u32::try_from(side).ok();
        if (of(mask.width_px), of(mask.height_px)) != (Some(width), Some(height)) {
            return Err(fault());
        }
        fits &= mask.runs.len() <= MAX_MASK_RUNS;
        runs += mask.runs.len();
    }
    Ok(fits.then_some(runs))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PICTURE: (u32, u32) = (640, 480);
    const TOO_LARGE: &str = "MESSAGE_TOO_LARGE";

    fn words(most: u32) -> MaskPrompt {
        MaskPrompt::Words {
            text: "a thing".to_owned(),
            most,
            score_min: 0.5,
        }
    }

    fn asked(prompts: Vec<MaskPrompt>, masks: Option<(u32, u32)>) -> Asked {
        Asked {
            client_ref: String::new(),
            model: "sam3".to_owned(),
            prompts,
            picture: PICTURE,
            masks,
            most_bytes: 8 << 20,
        }
    }

    fn found(runs: &[usize], size: (i32, i32)) -> pb::PromptResult {
        let candidate = |runs: &usize| pb::PromptCandidate {
            score: 0.9,
            mask: Some(pb::MaskRuns {
                width_px: size.0,
                height_px: size.1,
                runs: vec![1; *runs],
            }),
            ..pb::PromptCandidate::default()
        };
        pb::PromptResult {
            candidates: runs.iter().map(candidate).collect(),
            status: Some(item_status(None, None)),
        }
    }

    /// The reason of each result, empty where it is answered, and how many candidates it has.
    fn ended(answer: &pb::SegmentPromptResponse) -> Vec<(String, usize)> {
        let of = |result: &pb::PromptResult| {
            let reason = result.status.as_ref().map(|s| s.reason.clone());
            (reason.unwrap_or_default(), result.candidates.len())
        };
        answer.results.iter().map(of).collect()
    }

    #[test]
    fn a_prompt_that_passes_the_runs_of_a_mask_or_of_the_answer_fails_alone() {
        let masks = Some(PICTURE);
        let size = (640, 480);
        // one mask above the most a mask has, between two that are not
        let results = vec![
            found(&[MAX_MASK_RUNS], size),
            found(&[MAX_MASK_RUNS + 1], size),
            found(&[3, 3], size),
        ];
        let answer = respond(asked(vec![words(2); 3], masks), results).expect("an answer");
        let wanted = [
            (String::new(), 1),
            (TOO_LARGE.to_owned(), 0),
            (String::new(), 2),
        ];
        assert_eq!(ended(&answer), wanted);
        // eight full masks are the most of one answer: the ninth fails, and a small one still fits
        let mut results = vec![found(&[MAX_MASK_RUNS], size); 9];
        results.push(found(&[], size));
        let answer = respond(asked(vec![words(1); 10], masks), results).expect("an answer");
        let ended = ended(&answer);
        assert!(ended[..8].iter().all(|(why, n)| why.is_empty() && *n == 1));
        assert_eq!(ended[8], (TOO_LARGE.to_owned(), 0));
        assert_eq!(ended[9], (String::new(), 0));
    }

    #[test]
    fn an_answer_stays_inside_the_largest_message() {
        let outlined = || {
            let mut result = found(&[0; 128], (640, 480));
            for candidate in &mut result.candidates {
                candidate.mask = None;
                candidate.outline = vec![pb::Point { x: 0.5, y: 0.5 }; 256];
            }
            result
        };
        let one = outlined().encoded_len();
        let asked = asked(vec![words(128); 32], None);
        let answer = respond(asked, vec![outlined(); 32]).expect("an answer");
        assert!(answer.encoded_len() < 8 << 20, "{}", answer.encoded_len());
        let kept = ended(&answer)
            .iter()
            .filter(|(why, _)| why.is_empty())
            .count();
        assert_eq!(kept, ((8 << 20) - BESIDE_RESULTS) / one);
        assert!(kept < 32);
    }

    #[test]
    fn a_result_is_held_to_what_its_prompt_asked() {
        let shape = |score_min| MaskPrompt::Shape {
            include: Vec::new(),
            exclude: Vec::new(),
            score_min,
        };
        let size = (640, 480);
        let prompts = vec![shape(0.0), shape(0.95), words(2)];
        let results = vec![
            found(&[3, 3], size),
            found(&[3], size),
            found(&[3, 3, 3], size),
        ];
        let answer = respond(asked(prompts, Some(PICTURE)), results).expect("an answer");
        let found: Vec<usize> = ended(&answer).iter().map(|(_, n)| *n).collect();
        // a shape is one object and none below its score, words are as many as asked
        assert_eq!(found, [1, 0, 2]);
    }

    #[test]
    fn results_that_are_not_of_this_call_are_a_fault_of_the_engine() {
        let fault = |masks, results| {
            let refused = respond(asked(vec![words(1)], masks), results);
            refused.err().map(|refusal| refusal.reason())
        };
        let size = (640, 480);
        assert_eq!(fault(None, Vec::new()), Some(Reason::EngineFault));
        let two = vec![found(&[], size); 2];
        assert_eq!(fault(None, two), Some(Reason::EngineFault));
        // a mask of the coded size of a turned picture
        let turned = vec![found(&[3], (480, 640))];
        assert_eq!(fault(Some(PICTURE), turned), Some(Reason::EngineFault));
        let mut none = found(&[3], size);
        none.candidates[0].mask = None;
        assert_eq!(fault(Some(PICTURE), vec![none]), Some(Reason::EngineFault));
    }
}
