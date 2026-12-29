//! T1 and X1: one answer item per request item, in the order of the request.

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{Box as Rect, ClassifiedRegion, Task};
use prost::Message;

use super::keys::{OUTSIDE, key_of};
use super::{Found, looked};
use crate::compare::{TOLERANCE, equal};
use crate::context::{Context, refused};
use crate::wire::{Answer, Call, boxes, content, reflect};

/// Two equal items and a third one: an answer in reverse order puts the third one first, where the
/// two equal ones must agree. Within one call, so that it asks nothing of repeated calls.
fn pair_and_one<T: Clone>(same: T, other: T) -> Vec<T> {
    vec![same.clone(), same, other]
}

fn ensure(holds: bool, why: impl FnOnce() -> String) -> Result<(), String> {
    holds.then_some(()).ok_or_else(why)
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() <= TOLERANCE
}

fn twins(context: &Context, name: &str, a: &impl Message, b: &impl Message) -> Result<(), String> {
    let pair = reflect(&context.pool, name, a).zip(reflect(&context.pool, name, b));
    let (a, b) = pair.ok_or("an item the descriptors do not read")?;
    equal(&a, &b, &[]).map_err(|why| format!("two equal items are answered apart: {name}{why}"))
}

/// The images and the texts of a batch: two equal ones and another one.
fn items(context: &Context) -> (Vec<Vec<u8>>, Vec<String>) {
    let image = context.image().to_vec();
    let mut other = image.clone();
    // A decoder ignores a trailing byte; a fake answers from it.
    other.push(0);
    (
        pair_and_one(image, other),
        pair_and_one("a red car".to_owned(), "a dog".to_owned()),
    )
}

async fn batch(context: &Context, task: Task) -> Result<(), String> {
    let (images, texts) = items(context);
    let sources: Vec<_> = images.iter().map(|bytes| content(bytes)).collect();
    let mut call = context.sample(task, context.image()).ok_or("no sample")?;
    match &mut call {
        Call::Text(m) => m.images = sources,
        Call::EmbedText(m) => m.texts.clone_from(&texts),
        Call::Score(m) => {
            m.images = sources;
            m.texts.clone_from(&texts);
        }
        _ => return Ok(()),
    }
    match context.answer(call).await? {
        Answer::Text(response) => {
            let [first, second, _] = response.pages.as_slice() else {
                return Err(format!("Text: {} pages for 3 images", response.pages.len()));
            };
            twins(context, "TextPage", first, second)
        }
        Answer::EmbedText(response) => {
            let [first, second, _] = response.vectors.as_slice() else {
                return Err(format!(
                    "EmbedText: {} vectors for 3 texts",
                    response.vectors.len()
                ));
            };
            twins(context, "TextVector", first, second)
        }
        Answer::Score(response) => {
            let s = &response.similarities;
            ensure(response.image_status.len() == 3 && s.len() == 9, || {
                format!(
                    "Score: {} states and {} similarities for 3 by 3",
                    response.image_status.len(),
                    s.len()
                )
            })?;
            let rows = (0..3).all(|text| near(s[text], s[3 + text]));
            let columns = (0..3).all(|image| near(s[3 * image], s[3 * image + 1]));
            ensure(rows && columns, || {
                "Score: equal items are answered apart".to_owned()
            })
        }
        _ => Err("the answer of another method".to_owned()),
    }
}

/// What is wrong with one item of a batch: a file key outside the caller's mounts is the status of its
/// picture alone; a blank text refuses the call.
async fn alone(context: &Context, task: Task) -> Result<(), String> {
    let mut call = context.sample(task, context.image()).ok_or("no sample")?;
    match &mut call {
        Call::Text(m) => {
            m.images = vec![content(context.image()), key_of(OUTSIDE.to_owned(), 1)];
        }
        Call::EmbedText(m) => m.texts = vec!["a dog".to_owned(), " ".to_owned()],
        Call::Score(m) => m.texts = vec!["a dog".to_owned(), " ".to_owned()],
        _ => return Ok(()),
    }
    if task != Task::Text {
        let answer = context.send(call).await;
        return refused(answer, Reason::RequestMalformed, "a blank text").map(drop);
    }
    let Answer::Text(response) = context.answer(call).await? else {
        return Err("the answer of another method".to_owned());
    };
    let reasons: Vec<_> = response
        .pages
        .iter()
        .map(|page| page.status.as_ref().map_or("", |status| &status.reason))
        .collect();
    ensure(reasons == ["", Reason::MountNotAllowed.as_str()], || {
        format!("Text: a picture and a key outside the mounts end as {reasons:?}")
    })
}

pub(super) async fn t1(context: &Context) -> Found {
    let mut checked = false;
    for task in [Task::Text, Task::EmbedText, Task::Score] {
        if context.served(task) {
            batch(context, task).await?;
            alone(context, task).await?;
            checked = true;
        }
    }
    Ok(looked(checked))
}

/// The boxes answered are the boxes asked, in order.
fn in_order(method: &str, answered: &[Option<Rect>]) -> Result<(), String> {
    let asked = boxes();
    ensure(answered.len() == asked.len(), || {
        format!(
            "{method}: {} rows for {} boxes",
            answered.len(),
            asked.len()
        )
    })?;
    let same = asked.iter().zip(answered).all(|(asked, answered)| {
        answered.is_some_and(|a| {
            near(a.x1, asked.x1)
                && near(a.y1, asked.y1)
                && near(a.x2, asked.x2)
                && near(a.y2, asked.y2)
        })
    });
    ensure(same, || {
        format!("{method}: the boxes are not in the order asked")
    })
}

fn best_first(region: &ClassifiedRegion, top_k: usize) -> bool {
    region.classes.len() <= top_k && region.classes.is_sorted_by(|a, b| a.score >= b.score)
}

pub(super) async fn x1(context: &Context) -> Found {
    let mut checked = false;
    for task in [Task::Classify, Task::EmbedBoxes, Task::SegmentPrompt] {
        let Some(call) = context
            .sample(task, context.image())
            .filter(|_| context.served(task))
        else {
            continue;
        };
        let (top_k, prompts) = match &call {
            Call::Classify(m) => (m.spec.as_ref().map_or(1, |spec| spec.top_k.max(1)), 0),
            Call::SegmentPrompt(m) => (0, m.prompts.len()),
            _ => (0, 0),
        };
        match context.answer(call).await? {
            Answer::Classify(response) => {
                let regions = response.result.unwrap_or_default().regions;
                let answered: Vec<_> = regions.iter().map(|r| r.r#box).collect();
                in_order("Classify", &answered)?;
                let top_k = usize::try_from(top_k).unwrap_or(1);
                ensure(regions.iter().all(|r| best_first(r, top_k)), || {
                    format!("Classify: more than {top_k} classes or not best first")
                })?;
            }
            Answer::EmbedBoxes(response) => {
                let vectors = response.result.unwrap_or_default().vectors;
                let answered: Vec<_> = vectors.iter().map(|v| v.r#box).collect();
                in_order("EmbedBoxes", &answered)?;
            }
            Answer::SegmentPrompt(response) => {
                ensure(response.results.len() == prompts, || {
                    format!(
                        "SegmentPrompt: {} results for {prompts} prompts",
                        response.results.len()
                    )
                })?;
            }
            _ => return Err("the answer of another method".to_owned()),
        }
        checked = true;
    }
    Ok(looked(checked))
}
