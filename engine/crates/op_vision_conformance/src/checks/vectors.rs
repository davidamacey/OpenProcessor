//! S1 and S2: every vector travels with its space and fits it, and the text and image towers of
//! one space agree with `Score`.

use std::collections::HashSet;

use op_vision_proto::limits::MAX_VECTOR_LENGTH;
use op_vision_proto::v1beta1::{Task, VectorSpace};
use prost_reflect::{DynamicMessage, ReflectMessage};

use super::{Found, Verdict, looked, not_served, sampled};
use crate::compare::{TOLERANCE, floats};
use crate::context::Context;
use crate::walk::{Node, integer, text, walk};
use crate::wire::{Answer, Call};

/// How far a unit vector's length may be from one.
const UNIT_TOLERANCE: f32 = 1e-3;
const WORDS: &str = "a red car";

/// The space that covers a node: the nearest `space` or `identity_space` of it or its holders.
fn space_of(node: &Node<'_>) -> Option<DynamicMessage> {
    node.nearest("space")
        .filter(|space| space.descriptor().name() == "VectorSpace")
        .or_else(|| node.nearest("identity_space"))
}

fn fits(node: &Node<'_>, listed: &HashSet<&str>) -> Result<(), String> {
    let values = floats(node.message, "values");
    let holder = node.parent().ok_or("a vector held by nothing")?;
    if values.is_empty() {
        let may_be_empty = match holder.descriptor().name() {
            "Face" => true,
            "BoxVector" => !holder
                .get_field_by_name("embedded")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            _ => false,
        };
        return if may_be_empty {
            Ok(())
        } else {
            Err(format!("an empty vector in `{}`", node.field))
        };
    }
    if values.len() > MAX_VECTOR_LENGTH {
        return Err(format!("`{}` holds {} values", node.field, values.len()));
    }
    let space = space_of(node).ok_or_else(|| format!("`{}` has no space", node.field))?;
    let name = text(&space, "name");
    if !listed.contains(name.as_str()) {
        return Err(format!("the space `{name}` is not in the capabilities"));
    }
    let dimension = usize::try_from(integer(&space, "dimension")).unwrap_or(0);
    if values.len() != dimension {
        return Err(format!(
            "`{}` holds {} values in a space of {dimension}",
            node.field,
            values.len()
        ));
    }
    let unit = space
        .get_field_by_name("unit_length")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let length = values.iter().map(|v| v * v).sum::<f32>().sqrt();
    if unit && (length - 1.0).abs() > UNIT_TOLERANCE {
        return Err(format!("`{}` has the length {length}", node.field));
    }
    Ok(())
}

/// A result that exists to carry a vector carries one.
fn carries(node: &Node<'_>) -> Result<(), String> {
    let name = node.message.descriptor().name().to_owned();
    if matches!(name.as_str(), "EmbedImageResult" | "TextVector")
        && !node.message.has_field_by_name("vector")
    {
        return Err(format!("{name} with no vector"));
    }
    Ok(())
}

pub(super) async fn s1(context: &Context) -> Found {
    let listed: HashSet<&str> = context
        .capabilities
        .spaces
        .iter()
        .map(|space| space.name.as_str())
        .collect();
    let mut checked = false;
    for answer in sampled(context).await? {
        walk(&answer, &mut |node| {
            carries(node)?;
            // A track's vector has its space in a later event, `done`.
            let in_track = node
                .parent()
                .is_some_and(|p| p.descriptor().name() == "TrackEnded");
            if node.message.descriptor().name() == "Vector" && !in_track {
                fits(node, &listed)?;
                checked = true;
            }
            Ok(())
        })?;
    }
    Ok(looked(checked))
}

fn space_name(space: Option<&VectorSpace>) -> &str {
    space.map_or("", |space| space.name.as_str())
}

pub(super) async fn s2(context: &Context) -> Found {
    let tasks = [Task::EmbedText, Task::EmbedImage, Task::Score];
    if !tasks.iter().all(|task| context.served(*task)) {
        return Ok(not_served(
            "EmbedText, EmbedImage and Score are not all served",
        ));
    }
    let space = context.capabilities.default_image_space.clone();
    let mut calls = Vec::new();
    for task in tasks {
        let mut call = context.sample(task, context.image()).ok_or("no sample")?;
        // One text, so that the order of a batch (check T1) does not enter.
        match &mut call {
            Call::EmbedText(m) => {
                m.texts = vec![WORDS.to_owned()];
                m.space.clone_from(&space);
            }
            Call::EmbedImage(m) => m.spec.get_or_insert_default().space.clone_from(&space),
            Call::Score(m) => {
                m.texts = vec![WORDS.to_owned()];
                m.space.clone_from(&space);
            }
            _ => {}
        }
        calls.push(context.answer(call).await?);
    }
    let [
        Answer::EmbedText(words),
        Answer::EmbedImage(image),
        Answer::Score(score),
    ] = calls.as_slice()
    else {
        return Err("answers of the wrong methods".to_owned());
    };
    let image = image.result.clone().unwrap_or_default();
    let spaces = [
        space_name(words.space.as_ref()),
        space_name(image.space.as_ref()),
        space_name(score.space.as_ref()),
    ];
    if spaces.iter().any(|name| *name != space) {
        return Err(format!("asked for `{space}`, answered in {spaces:?}"));
    }
    let image = image.vector.unwrap_or_default().values;
    let words = words
        .vectors
        .first()
        .and_then(|v| v.vector.clone())
        .unwrap_or_default()
        .values;
    if image.len() != words.len() || image.is_empty() {
        return Err(format!(
            "vectors of {} and {} values",
            image.len(),
            words.len()
        ));
    }
    let dot: f32 = image.iter().zip(&words).map(|(a, b)| a * b).sum();
    let scored = score.similarities.first().copied().unwrap_or(f32::NAN);
    if (dot - scored).abs() <= TOLERANCE {
        Ok(Verdict::Passed)
    } else {
        Err(format!("Score says {scored}, the two vectors say {dot}"))
    }
}
