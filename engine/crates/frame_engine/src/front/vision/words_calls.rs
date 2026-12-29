//! The methods over words: `EmbedText`, and `Score`, which compares words with pictures. Words
//! become token numbers with the product's own tokenizers, and their rows go to the text tower of the
//! space as tensor calls, as `ModelInfer` runs one: no place of a photo in flight, bounded by the
//! call's deadline and by the model's own queue. One call of the model is out at a time, so two
//! callers take turns at it.

use std::collections::BTreeSet;
use std::sync::Arc;

use bytes::Bytes;
use gpu_frame::OutputTensor;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{self as pb, AnalyzeRequest, AnalyzeResponse, Task};
use op_vision_server::clients::Caller;
use op_vision_server::refusal::{Refusal, item_status};
use tokio::time::Instant;

use super::batch::{Pictures, pictures};
use super::call::{awake, refused};
use super::map::unit;
use super::models::{Facts, Kind};
use super::spaces::{ImageSpace, Subject, TextTower};
use super::words::{Tokens, Words, WordsError};
use super::{Vision, models, tasks};
use crate::front::State;
use crate::pipeline::{HostTensor, Pipeline, RequestState, TensorCall};

/// The datatype of a row of token numbers, and of a row of vector values.
const TOKENS: &str = "INT64";
const VALUES: &str = "FP32";

/// One vector per text of `request`, in the space it names.
///
/// # Errors
///
/// A list that is empty or holds a blank text, a space the engine does not offer, a text tower that
/// does not answer.
pub(super) async fn embed_text<P: Pipeline>(
    state: &State<P>,
    vision: &Vision,
    request: pb::EmbedTextRequest,
    shared: Arc<RequestState>,
) -> Result<pb::EmbedTextResponse, Refusal> {
    check_texts(&request.texts)?;
    // words are in every space that holds pictures, the ones that hold only boxes included
    let space = if request.space.is_empty() {
        vision.default_space(Subject::Frame)
    } else {
        vision.spaces.named(&request.space)
    }
    .ok_or_else(|| Refusal::new(Reason::SpaceUnknown).field("space"))?;
    awake(state)?;
    let tower = Tower::of(state, vision, space, &shared).await?;
    let rows = tokens(&vision.words, &space.text, request.texts).await?;
    let vectors = tower.vectors(state, &rows, &shared).await?;
    Ok(pb::EmbedTextResponse {
        client_ref: request.client_ref,
        space: Some(tower.space),
        vectors: vectors
            .into_iter()
            .zip(rows)
            .map(|(values, row)| pb::TextVector {
                vector: Some(pb::Vector { values }),
                truncated: row.truncated,
            })
            .collect(),
    })
}

/// The cosine of every picture of `request` with every text of it.
///
/// # Errors
///
/// What [`embed_text`] refuses, a space that holds no vector of a whole picture, and what
/// [`pictures`] refuses. A picture that fails is its own status.
pub(super) async fn score<P: Pipeline>(
    state: &Arc<State<P>>,
    vision: &Vision,
    caller: Caller,
    request: pb::ScoreRequest,
    shared: Arc<RequestState>,
) -> Result<pb::ScoreResponse, Refusal> {
    check_texts(&request.texts)?;
    if request.images.is_empty() {
        return Err(Refusal::new(Reason::RequestMalformed).field("images"));
    }
    let space = tasks::space_of(vision, Subject::Frame, &request.space, "space")?;
    awake(state)?;
    let tower = Tower::of(state, vision, space, &shared).await?;
    let rows = tokens(&vision.words, &space.text, request.texts).await?;
    let texts = tower.vectors(state, &rows, &shared).await?;
    if texts.iter().any(Vec::is_empty) {
        tracing::error!("a text tower answered a row with no direction");
        return Err(Refusal::new(Reason::ModelError));
    }
    let call = Pictures {
        caller,
        task: Task::EmbedImage,
        request: AnalyzeRequest {
            embed_image: Some(pb::EmbedImageSpec {
                space: space.space.clone(),
            }),
            ..AnalyzeRequest::default()
        },
        images: request.images,
    };
    let answers = pictures(state, vision, call, &shared).await?;
    let mut image_status = Vec::with_capacity(answers.len());
    let mut similarities = Vec::with_capacity(answers.len() * texts.len());
    for answer in answers {
        match answer.and_then(picture_vector) {
            Ok(picture) => {
                image_status.push(item_status(None, None));
                similarities.extend(texts.iter().map(|text| cosine(&picture, text)));
            }
            Err(refusal) => {
                image_status.push(refusal.item());
                similarities.extend(std::iter::repeat_n(0.0, texts.len()));
            }
        }
    }
    Ok(pb::ScoreResponse {
        client_ref: request.client_ref,
        space: Some(tower.space),
        image_status,
        similarities,
    })
}

/// No text to compare is a fault of the call, as the product's `/embed/text` has it.
fn check_texts(texts: &[String]) -> Result<(), Refusal> {
    if texts.is_empty() || texts.iter().any(|text| text.trim().is_empty()) {
        return Err(Refusal::new(Reason::RequestMalformed).field("texts"));
    }
    Ok(())
}

/// The unit vector of a picture's answer.
fn picture_vector(answer: AnalyzeResponse) -> Result<Vec<f32>, Refusal> {
    answer
        .embed_image
        .and_then(|result| result.vector)
        .map(|vector| vector.values)
        .filter(|values| !values.is_empty())
        .ok_or_else(|| Refusal::new(Reason::ModelError))
}

/// The cosine of two unit vectors, which rounding may carry just past 1.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    (dot as f32).clamp(-1.0, 1.0)
}

/// The rows of `texts` for `tower`, made off the async workers.
async fn tokens(
    words: &Arc<Words>,
    tower: &TextTower,
    texts: Vec<String>,
) -> Result<Vec<Tokens>, Refusal> {
    let (words, tower) = (Arc::clone(words), tower.clone());
    let made = tokio::task::spawn_blocking(move || {
        texts
            .iter()
            .map(|text| words.tokens(text, &tower))
            .collect::<Result<Vec<_>, WordsError>>()
    })
    .await;
    match made {
        Ok(Ok(rows)) => Ok(rows),
        Ok(Err(e)) => Err(unreadable(&e)),
        Err(e) => Err(unreadable(&e)),
    }
}

/// A text the engine could not turn into numbers: a defect, logged without the text.
fn unreadable(why: &dyn std::error::Error) -> Refusal {
    tracing::error!("texts could not be turned into token numbers: {why}");
    Refusal::new(Reason::EngineFault)
}

/// The text tower of a space, loaded.
struct Tower {
    facts: Facts,
    /// The space as an answer states it: by the image tower, so that a word's vector and a
    /// picture's say they may be compared.
    space: pb::VectorSpace,
    width: usize,
}

impl Tower {
    async fn of<P: Pipeline>(
        state: &State<P>,
        vision: &Vision,
        space: &ImageSpace,
        shared: &RequestState,
    ) -> Result<Self, Refusal> {
        let absent = || Refusal::new(Reason::ModelNotInstalled);
        let names = [&space.text.model, &space.image_model];
        let wanted = names.map(|name| (name.clone(), Kind::Plain)).into();
        let found =
            models::find(vision.model_dir.as_ref(), state.repository.as_ref(), wanted).await;
        let facts = |name: &String| {
            let found = found.get(&(name.clone(), Kind::Plain));
            found
                .and_then(|found| found.as_ref().ok())
                .ok_or_else(absent)
        };
        let [words, pictures] = names.map(facts);
        let (words, pictures) = (words?.clone(), pictures?);
        let until = models::wait_until(Instant::from_std(shared.clock.deadline));
        let wanted = BTreeSet::from([words.model.name.clone()]);
        let missed = models::ready(state.repository.as_ref(), wanted, until).await;
        if let Some((_, miss)) = missed.into_iter().next() {
            return Err(miss.refusal());
        }
        Ok(Self {
            facts: words,
            space: space.message(pictures.model.clone()),
            width: usize::try_from(space.dimension).map_err(|_| absent())?,
        })
    }

    /// The unit vector of each row, in the tower's own batch; an empty one for a row the model
    /// answered with no direction.
    async fn vectors<P: Pipeline>(
        &self,
        state: &State<P>,
        rows: &[Tokens],
        shared: &RequestState,
    ) -> Result<Vec<Vec<f32>>, Refusal> {
        let Some((input, output)) = self.facts.tensors() else {
            return Err(Refusal::new(Reason::ModelNotInstalled));
        };
        let batch = usize::try_from(self.facts.batch(u32::MAX)).unwrap_or(1);
        let mut vectors = Vec::with_capacity(rows.len());
        for rows in rows.chunks(batch.max(1)) {
            let ids: Vec<u8> = rows
                .iter()
                .flat_map(|row| &row.ids)
                .flat_map(|id| id.to_le_bytes())
                .collect();
            let length = rows.first().map_or(0, |row| row.ids.len());
            let call = TensorCall {
                model: self.facts.model.name.clone(),
                inputs: vec![HostTensor {
                    name: input.to_owned(),
                    datatype: TOKENS.to_owned(),
                    shape: vec![signed(rows.len()), signed(length)],
                    data: Bytes::from(ids),
                }],
                outputs: vec![output.to_owned()],
                deadline: Instant::from_std(shared.clock.deadline),
                turn: shared.turn(),
            };
            let answer = state.pipeline.infer_tensors(call).await;
            let answer = answer.map_err(|failure| refused(state, &failure))?;
            let read = values(&answer, output, rows.len(), self.width).ok_or_else(|| {
                tracing::error!("a text tower did not answer {VALUES} rows of its space");
                Refusal::new(Reason::EngineFault)
            })?;
            vectors.extend(read);
        }
        Ok(vectors)
    }
}

fn signed(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// The `rows` unit vectors of `width` values in the output `name`; `None` when the answer does not
/// hold them.
fn values(answer: &[OutputTensor], name: &str, rows: usize, width: usize) -> Option<Vec<Vec<f32>>> {
    let tensor = answer.iter().find(|tensor| tensor.name == name)?;
    let bytes = width.checked_mul(size_of::<f32>()).filter(|&n| n > 0)?;
    let shaped = tensor.shape == [signed(rows), signed(width)];
    if tensor.datatype != VALUES || !shaped || Some(tensor.data.len()) != bytes.checked_mul(rows) {
        return None;
    }
    let row = |data: &[u8]| {
        let values: Vec<f32> = data
            .as_chunks()
            .0
            .iter()
            .map(|&value| f32::from_le_bytes(value))
            .collect();
        unit(&values).unwrap_or_default()
    };
    Some(tensor.data.chunks_exact(bytes).map(row).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(datatype: &str, shape: &[i64], values: &[f32]) -> Vec<OutputTensor> {
        vec![OutputTensor {
            name: "out".to_owned(),
            datatype: datatype.to_owned(),
            shape: shape.to_vec(),
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }]
    }

    #[test]
    fn rows_of_a_tower_are_read_at_length_one_and_only_when_shaped_as_asked() {
        let rows = tensor("FP32", &[2, 2], &[3.0, 4.0, 0.0, 0.0]);
        assert_eq!(
            values(&rows, "out", 2, 2),
            Some(vec![vec![0.6, 0.8], Vec::new()])
        );
        assert_eq!(values(&rows, "other", 2, 2), None);
        assert_eq!(values(&rows, "out", 1, 2), None);
        assert_eq!(values(&rows, "out", 2, 0), None);
        let short = tensor("FP32", &[2, 2], &[3.0, 4.0, 0.0]);
        assert_eq!(values(&short, "out", 2, 2), None);
        let wrong = tensor("FP16", &[2, 2], &[3.0, 4.0, 0.0, 0.0]);
        assert_eq!(values(&wrong, "out", 2, 2), None);
    }

    #[test]
    fn a_cosine_stays_in_its_range() {
        assert_eq!(cosine(&[1.000_001, 0.0], &[1.000_001, 0.0]), 1.0);
        assert_eq!(cosine(&[1.000_001, 0.0], &[-1.000_001, 0.0]), -1.0);
    }
}
