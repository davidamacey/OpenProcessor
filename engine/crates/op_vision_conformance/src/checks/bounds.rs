//! B1: one item above a ceiling, or a time outside its bounds, is refused and names the field.

use op_vision_proto::limits::{
    CONTENT_HASH_BYTES, MAX_CLASS_FILTER_NAMES, MAX_CLASS_NAME_BYTES, MAX_CLIENT_REF_BYTES,
    MAX_CONDITIONS, MAX_FACES, MAX_KEY_BYTES, MAX_NAME_BYTES, MAX_PROMPT_BYTES, MAX_PROMPTS,
    MAX_RESULTS_PER_IMAGE, MAX_TEXT_BYTES, MAX_TOP_K, MAX_VEHICLE_BOXES, MAX_VEHICLE_CLASSES,
};
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::image_source::Source;
use op_vision_proto::v1beta1::{
    AnalyzeVideoRequest, Box as Rect, BoxFilter, Condition, FileKey, ImageSource, Limits, Prompt,
    Sampling, Task, VideoStart, analyze_video_request,
};
use tonic_types::StatusExt;

use super::{Found, looked};
use crate::context::{Context, refused};
use crate::wire::{Call, content};

/// One request above one ceiling: the method, the field its refusal must name and the change that
/// takes a valid request above the ceiling.
struct Above {
    task: Task,
    field: &'static str,
    reason: Reason,
    /// False when the live limits leave no room to go above this ceiling.
    change: fn(&mut Call, &Limits) -> bool,
}

fn text(length: usize) -> String {
    "a".repeat(length)
}

fn many(count: usize) -> Vec<String> {
    vec![text(1); count]
}

fn above(limit: i32) -> usize {
    usize::try_from(limit).unwrap_or(0) + 1
}

fn filter(call: &mut Call) -> Option<&mut BoxFilter> {
    let Call::Detect(m) = call else { return None };
    Some(
        m.spec
            .get_or_insert_default()
            .filter
            .get_or_insert_default(),
    )
}

fn key(call: &mut Call, key: FileKey) {
    call.set_image(ImageSource {
        source: Some(Source::Key(key)),
    });
}

macro_rules! case {
    ($task:ident, $field:literal, |$call:ident, $limits:ident| $change:expr) => {
        case!($task, $field, RequestMalformed, |$call, $limits| $change)
    };
    ($task:ident, $field:literal, $reason:ident, |$call:ident, $limits:ident| $change:expr) => {
        Above {
            task: Task::$task,
            field: $field,
            reason: Reason::$reason,
            change: |$call, $limits| {
                $change;
                true
            },
        }
    };
}

/// A change to the request of one variant.
macro_rules! on {
    ($call:ident, $variant:ident, |$m:ident| $change:expr) => {
        if let Call::$variant($m) = $call {
            $change;
        }
    };
}

/// The ceilings of the image methods' specs and keys.
fn spec_cases() -> Vec<Above> {
    vec![
        case!(Detect, "model", |call, _l| on!(call, Detect, |m| {
            m.spec.get_or_insert_default().model = text(MAX_NAME_BYTES + 1);
        })),
        case!(
            Detect,
            "class_names",
            |call, _l| if let Some(f) = filter(call) {
                f.class_names = many(MAX_CLASS_FILTER_NAMES + 1);
            }
        ),
        case!(
            Detect,
            "class_names",
            |call, _l| if let Some(f) = filter(call) {
                f.class_names = vec![text(MAX_CLASS_NAME_BYTES + 1)];
            }
        ),
        case!(
            Detect,
            "score_min",
            |call, _l| if let Some(f) = filter(call) {
                f.score_min = Some(1.5);
            }
        ),
        case!(
            Detect,
            "max_results",
            |call, _l| if let Some(f) = filter(call) {
                f.max_results = Some(MAX_RESULTS_PER_IMAGE as i32 + 1);
            }
        ),
        case!(Detect, "key", |call, _l| key(
            call,
            FileKey {
                key: text(MAX_KEY_BYTES + 1),
                ..FileKey::default()
            }
        )),
        case!(Detect, "content_hash", |call, _l| key(
            call,
            FileKey {
                key: "a/b".to_owned(),
                content_hash: text(CONTENT_HASH_BYTES + 1),
                ..FileKey::default()
            }
        )),
        case!(Classify, "boxes", |call, _l| on!(call, Classify, |m| {
            m.spec.get_or_insert_default().boxes = vec![Rect::default(); MAX_RESULTS_PER_IMAGE + 1];
        })),
        case!(Classify, "top_k", |call, _l| on!(call, Classify, |m| {
            m.spec.get_or_insert_default().top_k = MAX_TOP_K as i32 + 1;
        })),
        case!(EmbedBoxes, "boxes", |call, _l| on!(call, EmbedBoxes, |m| {
            m.spec.get_or_insert_default().boxes = vec![Rect::default(); MAX_RESULTS_PER_IMAGE + 1];
        })),
        case!(Plates, "vehicle_boxes", |call, _l| on!(call, Plates, |m| {
            m.spec.get_or_insert_default().vehicle_boxes =
                vec![Rect::default(); MAX_VEHICLE_BOXES + 1];
        })),
        case!(Plates, "vehicle_classes", |call, _l| on!(
            call,
            Plates,
            |m| {
                m.spec.get_or_insert_default().vehicle_classes = many(MAX_VEHICLE_CLASSES + 1);
            }
        )),
        case!(Faces, "max_faces", |call, _l| on!(call, Faces, |m| {
            m.spec.get_or_insert_default().max_faces = Some(MAX_FACES as i32 + 1);
        })),
    ]
}

/// The ceilings of the texts, the prompts, the conditions and the image itself.
fn input_cases() -> Vec<Above> {
    vec![
        case!(Text, "images", |call, limits| on!(call, Text, |m| {
            m.images = vec![content(b"a"); above(limits.max_text_images)];
        })),
        case!(EmbedText, "texts", |call, limits| on!(
            call,
            EmbedText,
            |m| {
                m.texts = many(above(limits.max_texts));
            }
        )),
        case!(EmbedText, "texts", |call, _l| on!(call, EmbedText, |m| {
            m.texts = vec![text(MAX_TEXT_BYTES + 1)];
        })),
        case!(EmbedText, "space", |call, _l| on!(call, EmbedText, |m| {
            m.space = text(MAX_NAME_BYTES + 1);
        })),
        case!(Score, "images", |call, limits| on!(call, Score, |m| {
            m.images = vec![content(b"a"); above(limits.max_score_images)];
        })),
        case!(Score, "texts", |call, limits| on!(call, Score, |m| {
            m.texts = many(above(limits.max_texts));
        })),
        case!(SegmentPrompt, "prompts", |call, _l| on!(
            call,
            SegmentPrompt,
            |m| {
                m.prompts = vec![Prompt::default(); MAX_PROMPTS + 1];
            }
        )),
        case!(SegmentPrompt, "text", |call, _l| on!(
            call,
            SegmentPrompt,
            |m| {
                if let Some(prompt) = m.prompts.first_mut() {
                    prompt.text = text(MAX_PROMPT_BYTES + 1);
                }
            }
        )),
        case!(Analyze, "conditions", |call, _l| on!(call, Analyze, |m| {
            m.conditions = vec![Condition::default(); MAX_CONDITIONS + 1];
        })),
        Above {
            task: Task::Detect,
            field: "content",
            reason: Reason::ImageTooLarge,
            change: image_above_the_limit,
        },
    ]
}

/// An image above its limit in a message below the message limit: a larger message is refused
/// before the field is read (check E4).
fn image_above_the_limit(call: &mut Call, limits: &Limits) -> bool {
    let room = limits.max_image_bytes + 1024 < limits.max_message_bytes;
    let Some(size) = usize::try_from(limits.max_image_bytes)
        .ok()
        .filter(|_| room)
    else {
        return false;
    };
    call.set_image(content(&vec![0; size + 1]))
}

/// Holds that a refusal is `INVALID_ARGUMENT`'s kind and names `field`.
fn names(status: &tonic::Status, field: &str, method: &str) -> Result<(), String> {
    let named = status.get_details_bad_request().is_some_and(|bad| {
        bad.field_violations
            .iter()
            .any(|v| v.field.ends_with(field))
    });
    named
        .then_some(())
        .ok_or_else(|| format!("{method}: the refusal does not name `{field}`"))
}

/// A `start` whose sampling breaks one rule on times.
fn sampled(sampling: Sampling) -> VideoStart {
    VideoStart {
        sampling: Some(sampling),
        ..VideoStart::default()
    }
}

async fn video_starts(context: &Context) -> Result<(), String> {
    let seconds = |seconds| Some(prost_types::Duration { seconds, nanos: 0 });
    let starts = [
        (
            "every",
            sampled(Sampling {
                every: seconds(-1),
                ..Sampling::default()
            }),
        ),
        (
            "start_offset",
            sampled(Sampling {
                start_offset: seconds(-1),
                ..Sampling::default()
            }),
        ),
        (
            "end_offset",
            sampled(Sampling {
                end_offset: seconds(-1),
                ..Sampling::default()
            }),
        ),
        // The range would be empty.
        (
            "end_offset",
            sampled(Sampling {
                start_offset: seconds(2),
                end_offset: seconds(2),
                ..Sampling::default()
            }),
        ),
        (
            "client_ref",
            VideoStart {
                client_ref: text(MAX_CLIENT_REF_BYTES + 1),
                ..VideoStart::default()
            },
        ),
        (
            "track_space",
            VideoStart {
                track_space: text(MAX_NAME_BYTES + 1),
                ..VideoStart::default()
            },
        ),
    ];
    for (field, start) in starts {
        let part = AnalyzeVideoRequest {
            part: Some(analyze_video_request::Part::Start(start)),
        };
        let run = context.video(&context.me(), vec![part], None).await;
        let method = format!("AnalyzeVideo `{field}` outside its bounds");
        let result = run.refusal.map_or(Ok(()), Err);
        let status = refused(result, Reason::RequestMalformed, &method)?;
        names(&status, field, &method)?;
    }
    Ok(())
}

pub(super) async fn b1(context: &Context) -> Found {
    let limits = context.capabilities.limits.clone().unwrap_or_default();
    let mut checked = false;
    let mut calls: Vec<(Call, &str, Reason)> = Vec::new();
    for task in crate::wire::UNARY {
        if let Some(mut call) = context.sample(*task, context.image())
            && context.served(*task)
        {
            *call.client_ref_mut() = text(MAX_CLIENT_REF_BYTES + 1);
            calls.push((call, "client_ref", Reason::RequestMalformed));
        }
    }
    for case in spec_cases().into_iter().chain(input_cases()) {
        if let Some(mut call) = context.sample(case.task, context.image())
            && context.served(case.task)
            && (case.change)(&mut call, &limits)
        {
            calls.push((call, case.field, case.reason));
        }
    }
    for (call, field, reason) in calls {
        let method = format!("{} `{field}` above its ceiling", call.name());
        let status = refused(context.send(call).await, reason, &method)?;
        names(&status, field, &method)?;
        checked = true;
    }
    if context.served(Task::AnalyzeVideo) {
        video_starts(context).await?;
        checked = true;
    }
    Ok(looked(checked))
}
