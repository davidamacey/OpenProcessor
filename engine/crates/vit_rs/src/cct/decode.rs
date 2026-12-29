//! The reader's answer: the best class of each character slot and its probability, and the text
//! they spell.
//!
//! The graph the engine served before ended in `softmax` and `argmax` over the classes of each
//! slot (`export/export_plate_reader.py`, `ocr_graph.add_argmax_outputs`): `indices` is the
//! first maximum, as `numpy.argmax`, and `scores` its probability. The softmax is monotonic, so the
//! class is the logits' first maximum; the probability is `1 / sum(exp(logit - max))`. A slot of the
//! pad character is empty and dropped wherever it stands (`frame_engine::branches::ocr::slots`).

/// What a reader answered for one image: per slot, the class and its probability.
#[derive(Debug, Clone, PartialEq)]
pub struct Read {
    /// The best class of each slot, an index into the manifest's class names.
    pub indices: Vec<i32>,
    /// That class's probability.
    pub scores: Vec<f32>,
}

/// Why an answer could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DecodeError {
    /// The logits are not whole slots of `classes` values, or `classes` is zero.
    #[error("{len} logits are not whole slots of {classes} classes")]
    Shape {
        /// Values given.
        len: usize,
        /// Classes per slot.
        classes: usize,
    },
    /// A class index is outside the alphabet.
    #[error("class {class} is outside the {classes} characters of the alphabet")]
    Class {
        /// The index.
        class: i32,
        /// Characters in the alphabet.
        classes: usize,
    },
    /// A logit is not finite.
    #[error("a logit is not finite")]
    NotFinite,
    /// A value given as a probability is outside `0..=1`.
    #[error("a value is not a probability: the graph's answer is not a softmax's")]
    NotProbabilities,
}

/// The best class of each slot of `logits` (`[slots][classes]`) and its probability.
///
/// # Errors
///
/// [`DecodeError::Shape`] for logits that are not whole slots; [`DecodeError::NotFinite`] for a NaN
/// or infinite logit.
pub fn read(logits: &[f32], classes: usize) -> Result<Read, DecodeError> {
    best_of_slots(logits, classes, |slot, top| {
        1.0 / slot.iter().map(|v| (v - top).exp()).sum::<f32>()
    })
}

/// How far above 1 a half precision softmax may round.
const PROBABILITY_SLACK: f32 = 0.01;

/// The best class of each slot of `probabilities` (`[slots][classes]`), of a graph that ends in the
/// softmax itself (the TensorRT engine of the reader), and its probability. A second softmax would
/// leave every score near `e / (e + classes - 1)`, below any floor.
///
/// # Errors
///
/// As [`read`]; [`DecodeError::NotProbabilities`] for a value outside `0..=1`: logits.
pub fn read_probabilities(probabilities: &[f32], classes: usize) -> Result<Read, DecodeError> {
    let range = 0.0..=1.0 + PROBABILITY_SLACK;
    if probabilities
        .iter()
        .any(|v| v.is_finite() && !range.contains(v))
    {
        return Err(DecodeError::NotProbabilities);
    }
    best_of_slots(probabilities, classes, |_, top| top.min(1.0))
}

/// The first maximum of each slot of `values`, scored by `score` of the slot and its maximum.
fn best_of_slots(
    values: &[f32],
    classes: usize,
    score: impl Fn(&[f32], f32) -> f32,
) -> Result<Read, DecodeError> {
    if classes == 0 || values.is_empty() || !values.len().is_multiple_of(classes) {
        return Err(DecodeError::Shape {
            len: values.len(),
            classes,
        });
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(DecodeError::NotFinite);
    }
    let mut indices = Vec::with_capacity(values.len() / classes);
    let mut scores = Vec::with_capacity(indices.capacity());
    for slot in values.chunks(classes) {
        // The first maximum: a later equal value does not replace it.
        let (best, top) = slot
            .iter()
            .enumerate()
            .fold(
                (0usize, slot[0]),
                |(bi, bv), (i, v)| {
                    if *v > bv { (i, *v) } else { (bi, bv) }
                },
            );
        indices.push(i32::try_from(best).unwrap_or(i32::MAX));
        scores.push(score(slot, top));
    }
    Ok(Read { indices, scores })
}

impl Read {
    /// The text: the characters of the classes read, in slot order, the pad character dropped.
    ///
    /// # Errors
    ///
    /// [`DecodeError::Class`] for a class outside `alphabet`.
    pub fn text(&self, alphabet: &[String], pad: &str) -> Result<String, DecodeError> {
        let mut out = String::new();
        for &class in &self.indices {
            let c = usize::try_from(class)
                .ok()
                .and_then(|i| alphabet.get(i))
                .ok_or(DecodeError::Class {
                    class,
                    classes: alphabet.len(),
                })?;
            if c != pad {
                out.push_str(c);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{DecodeError, read, read_probabilities};

    #[test]
    fn a_softmaxs_answer_keeps_its_own_probabilities_and_first_maximum() {
        let got = read_probabilities(&[0.01, 0.97, 0.02, 0.4, 0.4, 0.2], 3).expect("a read");
        assert_eq!(got.indices, [1, 0]);
        assert_eq!(got.scores, [0.97, 0.4]);
        // half precision may round a certain class just above 1
        let sure = read_probabilities(&[1.0005, 0.0], 2).expect("a read");
        assert_eq!(sure.scores, [1.0]);
    }

    #[test]
    fn logits_are_refused_as_probabilities_and_both_readers_refuse_the_same_shapes() {
        assert_eq!(
            read_probabilities(&[9.0, -3.0], 2),
            Err(DecodeError::NotProbabilities)
        );
        for reader in [read, read_probabilities] {
            assert_eq!(
                reader(&[0.5; 5], 2),
                Err(DecodeError::Shape { len: 5, classes: 2 })
            );
            assert_eq!(reader(&[f32::NAN, 0.5], 2), Err(DecodeError::NotFinite));
        }
    }
}
