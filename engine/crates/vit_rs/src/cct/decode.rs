//! The reader's answer: the best class of each character slot and its probability, and the text
//! they spell.
//!
//! The graph the engine served before ended in `softmax` and `argmax` over the classes of each
//! slot (`export/export_identity_text_reader.py`, `ocr_graph.add_argmax_outputs`): `indices` is the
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
}

/// The best class of each slot of `logits` (`[slots][classes]`) and its probability.
///
/// # Errors
///
/// [`DecodeError::Shape`] for logits that are not whole slots; [`DecodeError::NotFinite`] for a NaN
/// or infinite logit.
pub fn read(logits: &[f32], classes: usize) -> Result<Read, DecodeError> {
    if classes == 0 || logits.is_empty() || !logits.len().is_multiple_of(classes) {
        return Err(DecodeError::Shape {
            len: logits.len(),
            classes,
        });
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(DecodeError::NotFinite);
    }
    let mut indices = Vec::with_capacity(logits.len() / classes);
    let mut scores = Vec::with_capacity(indices.capacity());
    for slot in logits.chunks(classes) {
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
        let total: f32 = slot.iter().map(|v| (v - top).exp()).sum();
        indices.push(i32::try_from(best).unwrap_or(i32::MAX));
        scores.push(1.0 / total);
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
