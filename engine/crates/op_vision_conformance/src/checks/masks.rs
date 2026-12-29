//! MK1 to MK6: a prompt of `SegmentPrompt` with points or a box, the mask it answers and what is
//! refused. The kit reads the run lengths itself: it is a judge and shares no code with their writer.

use op_vision_proto::limits::{MAX_ANSWER_MASK_RUNS, MAX_MASK_RUNS, MAX_MASK_SIDE};
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{
    Box as Rect, ItemState, Limits, MaskRuns, Point, Prompt, PromptCandidate, SegmentPromptRequest,
    SegmentPromptResponse, Task,
};
use tonic_types::StatusExt;

use super::{Found, Verdict, not_served};
use crate::context::{Context, refused};
use crate::wire::{Answer, Call, content};

const NO_SUCH_NAME: &str = "op-conformance-no-such-name";
/// Where the kit clicks.
const MIDDLE: Point = Point { x: 0.5, y: 0.5 };
/// How far toward a side of the mask's box the kit's exclude point lies.
const TOWARD_THE_SIDE: f32 = 0.6;

fn ensure(holds: bool, why: impl FnOnce() -> String) -> Result<(), String> {
    holds.then_some(()).ok_or_else(why)
}

fn click() -> Prompt {
    Prompt {
        include: vec![MIDDLE],
        ..Prompt::default()
    }
}

fn words() -> Prompt {
    Prompt {
        text: "a wheel".to_owned(),
        ..Prompt::default()
    }
}

fn boxed() -> Prompt {
    Prompt {
        r#box: Some(Rect {
            x1: 0.2,
            y1: 0.2,
            x2: 0.7,
            y2: 0.7,
        }),
        ..Prompt::default()
    }
}

fn limits(context: &Context) -> Limits {
    context.capabilities.limits.clone().unwrap_or_default()
}

/// A call for the masks of `prompts` over the kit's first image.
fn request(context: &Context, prompts: Vec<Prompt>) -> SegmentPromptRequest {
    SegmentPromptRequest {
        image: Some(content(context.image())),
        prompts,
        want_masks: true,
        ..SegmentPromptRequest::default()
    }
}

fn call(request: SegmentPromptRequest) -> Call {
    Call::SegmentPrompt(Box::new(request))
}

/// The answer, with one result for every prompt and none that failed.
async fn ask(
    context: &Context,
    request: SegmentPromptRequest,
) -> Result<SegmentPromptResponse, String> {
    let prompts = request.prompts.len();
    let Answer::SegmentPrompt(response) = context.answer(call(request)).await? else {
        return Err("the answer of another method".to_owned());
    };
    ensure(response.results.len() == prompts, || {
        format!("{} results for {prompts} prompts", response.results.len())
    })?;
    for result in &response.results {
        let status = result.status.clone().unwrap_or_default();
        ensure(status.state() == ItemState::Ok, || {
            format!("a prompt failed: {}", status.reason)
        })?;
    }
    Ok(*response)
}

fn candidates(response: &SegmentPromptResponse) -> impl Iterator<Item = &PromptCandidate> {
    response
        .results
        .iter()
        .flat_map(|result| &result.candidates)
}

fn mask_of(candidate: &PromptCandidate) -> Result<&MaskRuns, String> {
    candidate
        .mask
        .as_ref()
        .ok_or_else(|| "a candidate with no mask where masks are wanted".to_owned())
}

/// Holds that the runs are a mask of the size they state, and gives the box around its set pixels:
/// the pixels are numbered down each column, and every second run, from the second on, is set.
fn read(mask: &MaskRuns) -> Result<Option<Rect>, String> {
    let (height, width) = (mask.height_px, mask.width_px);
    let side = 1..=MAX_MASK_SIDE as i32;
    ensure(side.contains(&height) && side.contains(&width), || {
        format!("a mask of {width} x {height} pixels")
    })?;
    ensure(mask.runs.len() <= MAX_MASK_RUNS, || {
        format!("a mask of {} runs", mask.runs.len())
    })?;
    ensure(mask.runs.iter().skip(1).all(|run| *run > 0), || {
        "a run of 0 after the first".to_owned()
    })?;
    let (height, width) = (height.unsigned_abs(), width.unsigned_abs());
    let pixels = u64::from(height) * u64::from(width);
    let sum: u64 = mask.runs.iter().map(|run| u64::from(*run)).sum();
    ensure(sum == pixels, || {
        format!("the runs add up to {sum} of {pixels} pixels")
    })?;
    let column = u64::from(height);
    let mut start = 0;
    let mut bounds: Option<[u64; 4]> = None;
    for (index, run) in mask.runs.iter().enumerate() {
        let end = start + u64::from(*run);
        if index % 2 == 1 {
            let (x0, x1) = (start / column, (end - 1) / column + 1);
            // a run over two columns or more reaches the top and the bottom
            let (y0, y1) = if x1 - x0 > 1 {
                (0, column)
            } else {
                (start % column, (end - 1) % column + 1)
            };
            let [a, b, c, d] = bounds.unwrap_or([x0, y0, x1, y1]);
            bounds = Some([a.min(x0), b.min(y0), c.max(x1), d.max(y1)]);
        }
        start = end;
    }
    Ok(bounds.map(|[x0, y0, x1, y1]| Rect {
        x1: x0 as f32 / width as f32,
        y1: y0 as f32 / height as f32,
        x2: x1 as f32 / width as f32,
        y2: y1 as f32 / height as f32,
    }))
}

/// Whether two boxes are the same to half a pixel of the mask.
fn same_box(a: Rect, b: Rect, mask: &MaskRuns) -> bool {
    let (x, y) = (0.5 / mask.width_px as f32, 0.5 / mask.height_px as f32);
    (a.x1 - b.x1).abs() <= x
        && (a.x2 - b.x2).abs() <= x
        && (a.y1 - b.y1).abs() <= y
        && (a.y2 - b.y2).abs() <= y
}

/// A point inside `area`, on the way from the kit's click to the side that is farthest from it.
fn beside_the_click(area: Rect) -> Point {
    let sides = [
        (area.x1, MIDDLE.y),
        (area.x2, MIDDLE.y),
        (MIDDLE.x, area.y1),
        (MIDDLE.x, area.y2),
    ];
    let far = |(x, y): &(f32, f32)| (x - MIDDLE.x).hypot(y - MIDDLE.y);
    let (x, y) = sides
        .into_iter()
        .max_by(|a, b| far(a).total_cmp(&far(b)))
        .unwrap_or((MIDDLE.x, MIDDLE.y));
    Point {
        x: (MIDDLE.x + (x - MIDDLE.x) * TOWARD_THE_SIDE).clamp(0.0, 1.0),
        y: (MIDDLE.y + (y - MIDDLE.y) * TOWARD_THE_SIDE).clamp(0.0, 1.0),
    }
}

const NOT_SERVED: &str = "SegmentPrompt is not served";
const NO_OBJECT: &str = "the engine found no object at the kit's point";

pub(super) async fn mk1(context: &Context) -> Found {
    if !context.served(Task::SegmentPrompt) {
        return Ok(not_served(NOT_SERVED));
    }
    let response = ask(context, request(context, vec![click(), words()])).await?;
    let pointed = response.results.first().map_or(0, |r| r.candidates.len());
    ensure(pointed <= 1, || {
        format!("{pointed} candidates for one include point")
    })?;
    let image = response.image.ok_or("no ImageInfo")?;
    let mut runs = 0;
    for candidate in candidates(&response) {
        let mask = mask_of(candidate)?;
        ensure(
            (mask.width_px, mask.height_px) == (image.width_px, image.height_px),
            || {
                format!(
                    "a mask of {} x {} for a picture of {} x {}",
                    mask.width_px, mask.height_px, image.width_px, image.height_px
                )
            },
        )?;
        read(mask)?;
        runs += mask.runs.len();
    }
    ensure(runs <= MAX_ANSWER_MASK_RUNS, || {
        format!("{runs} runs in one answer")
    })?;
    let unasked = SegmentPromptRequest {
        want_masks: false,
        ..request(context, vec![click()])
    };
    let unasked = ask(context, unasked).await?;
    ensure(candidates(&unasked).all(|c| c.mask.is_none()), || {
        "a mask that was not wanted".to_owned()
    })?;
    if pointed == 0 {
        return Ok(not_served(NO_OBJECT));
    }
    Ok(Verdict::Passed)
}

/// The masks of an answer, to compare two answers by.
fn every_mask(response: &SegmentPromptResponse) -> Vec<Option<MaskRuns>> {
    candidates(response).map(|c| c.mask.clone()).collect()
}

pub(super) async fn mk2(context: &Context) -> Found {
    if !context.served(Task::SegmentPrompt) {
        return Ok(not_served(NOT_SERVED));
    }
    let alone = ask(context, request(context, vec![click()])).await?;
    let Some(area) = candidates(&alone).next().and_then(|c| c.r#box) else {
        return Ok(not_served(NO_OBJECT));
    };
    let with = Prompt {
        exclude: vec![beside_the_click(area)],
        ..click()
    };
    let with = ask(context, request(context, vec![with])).await?;
    ensure(every_mask(&alone) != every_mask(&with), || {
        "an exclude point inside the mask changed nothing".to_owned()
    })?;
    Ok(Verdict::Passed)
}

/// Prompts that are no prompt, each with what it is.
fn malformed(most: usize) -> Vec<(&'static str, Prompt)> {
    let at = |x, y| Prompt {
        include: vec![Point { x, y }],
        ..Prompt::default()
    };
    vec![
        (
            "words with points",
            Prompt {
                include: vec![MIDDLE],
                ..words()
            },
        ),
        ("neither words nor a shape", Prompt::default()),
        (
            "exclude points alone",
            Prompt {
                exclude: vec![MIDDLE],
                ..Prompt::default()
            },
        ),
        (
            "one point too many",
            Prompt {
                include: vec![MIDDLE; most / 2 + 1],
                exclude: vec![MIDDLE; most - most / 2],
                ..Prompt::default()
            },
        ),
        ("a point outside the picture", at(1.2, 0.5)),
        ("a point that is no number", at(f32::NAN, 0.5)),
        (
            "two candidates for a point",
            Prompt {
                max_candidates: Some(2),
                ..click()
            },
        ),
    ]
}

pub(super) async fn mk3(context: &Context) -> Found {
    if !context.served(Task::SegmentPrompt) {
        return Ok(not_served(NOT_SERVED));
    }
    let most = usize::try_from(limits(context).max_prompt_points).unwrap_or(0);
    for (what, prompt) in malformed(most) {
        let answer = context.send(call(request(context, vec![prompt]))).await;
        let status = refused(answer, Reason::RequestMalformed, what)?;
        let named = status.get_details_bad_request().is_some_and(|bad| {
            bad.field_violations
                .iter()
                .any(|v| v.field.starts_with("prompts"))
        });
        ensure(named, || {
            format!("{what}: the refusal names no field of the prompts")
        })?;
    }
    Ok(Verdict::Passed)
}

pub(super) async fn mk4(context: &Context) -> Found {
    if !context.served(Task::SegmentPrompt) {
        return Ok(not_served(NOT_SERVED));
    }
    let mut prompts = vec![click()];
    if limits(context).max_prompt_boxes > 0 {
        prompts.push(boxed());
    }
    let response = ask(context, request(context, prompts)).await?;
    let mut looked_at = false;
    for candidate in candidates(&response) {
        let mask = mask_of(candidate)?;
        let bounds = read(mask)?.ok_or("a candidate with an empty mask")?;
        let area = candidate.r#box.ok_or("a candidate with no box")?;
        ensure(same_box(area, bounds, mask), || {
            format!("the box {area:?} is not the bounds of the mask {bounds:?}")
        })?;
        looked_at = true;
    }
    Ok(if looked_at {
        Verdict::Passed
    } else {
        not_served(NO_OBJECT)
    })
}

pub(super) async fn mk5(context: &Context) -> Found {
    if !context.served(Task::SegmentPrompt) {
        return Ok(not_served(NOT_SERVED));
    }
    // the box second: the refusal of the whole call says which prompt holds it
    let asked = request(context, vec![words(), boxed()]);
    if limits(context).max_prompt_boxes > 0 {
        let response = ask(context, asked).await?;
        let boxed = response.results.get(1).map_or(0, |r| r.candidates.len());
        ensure(boxed <= 1, || format!("{boxed} candidates for a box"))?;
        candidates(&response).try_for_each(|c| read(mask_of(c)?).map(drop))?;
        return Ok(Verdict::Passed);
    }
    let answer = context.send(call(asked)).await;
    let what = "a box where max_prompt_boxes is 0";
    let status = refused(answer, Reason::PromptNotSupported, what)?;
    let named = status.get_details_bad_request().is_some_and(|bad| {
        bad.field_violations
            .iter()
            .any(|v| v.field == "prompts[1].box")
    });
    ensure(named, || {
        format!("{what}: the refusal does not name `prompts[1].box`")
    })?;
    Ok(Verdict::Passed)
}

pub(super) async fn mk6(context: &Context) -> Found {
    if !context.served(Task::SegmentPrompt) {
        return Ok(not_served(NOT_SERVED));
    }
    let served: Vec<String> = context
        .capability(Task::SegmentPrompt)
        .into_iter()
        .flat_map(|capability| &capability.models)
        .filter_map(|model| model.model.as_ref().map(|model| model.name.clone()))
        .collect();
    let named = |model: &str| SegmentPromptRequest {
        model: model.to_owned(),
        ..request(context, vec![click()])
    };
    let answer = context.send(call(named(NO_SUCH_NAME))).await;
    let what = "a model name that is not served";
    let status = refused(answer, Reason::ModelUnknown, what)?;
    for name in &served {
        ensure(status.message().contains(name.as_str()), || {
            format!("{what}: the message does not list `{name}`")
        })?;
    }
    for name in &served {
        ask(context, named(name)).await?;
    }
    Ok(Verdict::Passed)
}
