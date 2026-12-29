//! What each photo was answered with, so two runs can be compared on the photos both saw.
//!
//! A run lasts a time window and walks the list round robin, so a faster engine answers more
//! photos: one digest over the window's answers would differ between two equal engines. The
//! digests are therefore kept per list index.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde_json::json;
use sha2::{Digest, Sha256};

use crate::list::hex;
use crate::proto::ModelInferResponse;
use crate::proto::model_infer_response::InferOutputTensor;
use crate::row::AnswerEvidence;

/// The outputs that hold decisions (classes, counts, texts, the size), not float measurements;
/// every BOOL output joins them by its datatype. What follows the float boxes (crop sums, JPEG
/// bytes) is left out: it can move with a box's last digit.
const DISCRETE: [&str; 12] = [
    "crop_class_ids",
    "det_classes",
    "det_source",
    "face_overflow",
    "obb_classes",
    "ocr_overflow",
    "ocr_texts",
    "pose_classes",
    "region_classes",
    "region_counts",
    "size",
    "status",
];

/// The route can differ with the engine's load while the answer does not: in neither digest.
const NOT_AN_ANSWER: &str = "decode_route";

/// The two digests of one answer, each over the name, datatype, shape and bytes of its outputs,
/// taken in name order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Digests {
    /// Over the decisions only.
    pub discrete: [u8; 32],
    /// Over every output but `decode_route`.
    pub all: [u8; 32],
}

/// One output under its lengths, so that no two different outputs feed the same bytes.
fn feed(hasher: &mut Sha256, output: &InferOutputTensor, raw: &[u8]) {
    hasher.update((output.name.len() as u64).to_le_bytes());
    hasher.update(&output.name);
    hasher.update((output.datatype.len() as u64).to_le_bytes());
    hasher.update(&output.datatype);
    hasher.update((output.shape.len() as u64).to_le_bytes());
    for dim in &output.shape {
        hasher.update(dim.to_le_bytes());
    }
    hasher.update((raw.len() as u64).to_le_bytes());
    hasher.update(raw);
}

impl Digests {
    /// The digests of a response that carries one raw content per output.
    pub fn of(response: &ModelInferResponse) -> Self {
        let mut outputs: Vec<_> = response
            .outputs
            .iter()
            .zip(&response.raw_output_contents)
            .collect();
        outputs.sort_unstable_by(|a, b| a.0.name.cmp(&b.0.name));
        let mut discrete = Sha256::new();
        let mut all = Sha256::new();
        for (output, raw) in outputs {
            if output.name == NOT_AN_ANSWER {
                continue;
            }
            feed(&mut all, output, raw);
            if output.datatype == "BOOL" || DISCRETE.contains(&output.name.as_str()) {
                feed(&mut discrete, output, raw);
            }
        }
        Self {
            discrete: discrete.finalize().into(),
            all: all.finalize().into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Seen {
    digests: Digests,
    unstable: bool,
}

/// Every answered photo's digests over one run, by list index.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Answers {
    seen: BTreeMap<usize, Seen>,
}

impl Answers {
    /// Keep one answer to photo `index`. A photo answered again with other `discrete` digests is
    /// unstable.
    pub fn record(&mut self, index: usize, digests: Digests) {
        let seen = self.seen.entry(index).or_insert(Seen {
            digests,
            unstable: false,
        });
        seen.unstable |= seen.digests.discrete != digests.discrete;
        // The smaller pair is kept, so what is reported does not depend on the order of arrival.
        seen.digests = seen.digests.min(digests);
    }

    /// The row's account of a run over a list of `list_photos` photos.
    pub fn evidence(&self, list_photos: usize) -> AnswerEvidence {
        let whole = self.seen.len() == list_photos;
        AnswerEvidence {
            photos: self.seen.len(),
            list_photos,
            unstable: self.seen.values().filter(|s| s.unstable).count(),
            discrete: whole.then(|| self.combined(|d| d.discrete)),
            all: whole.then(|| self.combined(|d| d.all)),
        }
    }

    /// The SHA-256 over one kind of digest of every photo, in list order.
    fn combined(&self, kind: fn(&Digests) -> [u8; 32]) -> String {
        let mut hasher = Sha256::new();
        for seen in self.seen.values() {
            hasher.update(kind(&seen.digests));
        }
        let sum: [u8; 32] = hasher.finalize().into();
        hex(&sum)
    }

    /// One JSON line per answered photo, in list order: `index`, the hexadecimal `discrete` and
    /// `all` digests, and whether the photo was `unstable`.
    pub fn json_lines(&self) -> String {
        let mut out = String::new();
        for (index, seen) in &self.seen {
            let line = json!({
                "index": index,
                "discrete": hex(&seen.digests.discrete),
                "all": hex(&seen.digests.all),
                "unstable": seen.unstable,
            });
            let _ = writeln!(out, "{line}");
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::*;

    /// A response with one output of each kind the digests treat differently.
    fn answer() -> ModelInferResponse {
        let outputs: [(&str, &str, &[u8]); 6] = [
            ("status", "BYTES", b"ok"),
            ("decode_route", "BYTES", b"gpu"),
            ("det_classes", "INT32", &[1, 0, 0, 0]),
            ("det_boxes", "FP32", &[0, 0, 128, 63]),
            ("crop_embedded", "BOOL", &[1]),
            ("blur_sums", "INT64", &[7, 0, 0, 0, 0, 0, 0, 0]),
        ];
        let mut response = ModelInferResponse::default();
        for (name, datatype, raw) in outputs {
            response.outputs.push(InferOutputTensor {
                name: name.into(),
                datatype: datatype.into(),
                shape: vec![1],
                ..Default::default()
            });
            response
                .raw_output_contents
                .push(Bytes::copy_from_slice(raw));
        }
        response
    }

    fn at(response: &ModelInferResponse, name: &str) -> usize {
        response
            .outputs
            .iter()
            .position(|o| o.name == name)
            .unwrap()
    }

    /// `answer()` with one bit of the output `name` flipped.
    fn flipped(name: &str) -> ModelInferResponse {
        let mut response = answer();
        let i = at(&response, name);
        let mut raw = response.raw_output_contents[i].to_vec();
        raw[0] ^= 1;
        response.raw_output_contents[i] = Bytes::from(raw);
        response
    }

    #[test]
    fn every_named_decision_is_an_output_of_the_protocol() {
        let contract: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../contracts/json/frame_engine_v1.json"
        )))
        .unwrap();
        let outputs: Vec<_> = contract["outputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| o["name"].as_str().unwrap())
            .collect();
        for name in DISCRETE.iter().chain([&NOT_AN_ANSWER]) {
            assert!(
                outputs.contains(name),
                "{name} is no output of the protocol"
            );
        }
    }

    #[test]
    fn the_order_of_the_outputs_does_not_change_the_digests() {
        let mut reversed = answer();
        reversed.outputs.reverse();
        reversed.raw_output_contents.reverse();
        assert_eq!(Digests::of(&reversed), Digests::of(&answer()));
    }

    #[test]
    fn a_changed_decision_changes_both_digests() {
        let base = Digests::of(&answer());
        for name in ["status", "det_classes", "crop_embedded"] {
            let changed = Digests::of(&flipped(name));
            assert_ne!(changed.discrete, base.discrete, "{name}");
            assert_ne!(changed.all, base.all, "{name}");
        }
    }

    #[test]
    fn a_changed_measurement_changes_only_the_digest_of_all() {
        let base = Digests::of(&answer());
        for name in ["det_boxes", "blur_sums"] {
            let changed = Digests::of(&flipped(name));
            assert_eq!(changed.discrete, base.discrete, "{name}");
            assert_ne!(changed.all, base.all, "{name}");
        }
    }

    #[test]
    fn the_decode_route_is_in_neither_digest() {
        assert_eq!(
            Digests::of(&flipped("decode_route")),
            Digests::of(&answer())
        );
    }

    #[test]
    fn a_shape_or_a_datatype_is_part_of_the_answer() {
        let base = Digests::of(&answer());
        let mut shaped = answer();
        let i = at(&shaped, "det_classes");
        shaped.outputs[i].shape = vec![1, 1];
        assert_ne!(Digests::of(&shaped).discrete, base.discrete);
        let mut typed = answer();
        typed.outputs[i].datatype = "UINT32".into();
        assert_ne!(Digests::of(&typed).discrete, base.discrete);
    }

    fn digests(discrete: u8, all: u8) -> Digests {
        Digests {
            discrete: [discrete; 32],
            all: [all; 32],
        }
    }

    #[test]
    fn a_photo_answered_two_ways_is_counted_unstable_once() {
        let mut answers = Answers::default();
        for d in [digests(1, 1), digests(1, 1), digests(2, 2), digests(1, 1)] {
            answers.record(0, d);
        }
        // only the measurements moved: not unstable
        answers.record(1, digests(1, 1));
        answers.record(1, digests(1, 2));
        assert_eq!(answers.evidence(2).unstable, 1);
    }

    #[test]
    fn the_combined_digests_need_every_photo_and_ignore_the_order_of_arrival() {
        let of = |records: &[(usize, Digests)]| {
            let mut answers = Answers::default();
            for &(index, d) in records {
                answers.record(index, d);
            }
            answers.evidence(2)
        };
        let part = of(&[(1, digests(3, 4))]);
        assert_eq!((part.photos, part.list_photos), (1, 2));
        assert_eq!((part.discrete, part.all), (None, None));
        let one = of(&[(0, digests(1, 2)), (1, digests(3, 4)), (1, digests(5, 6))]);
        let other = of(&[(1, digests(5, 6)), (1, digests(3, 4)), (0, digests(1, 2))]);
        assert!(one.discrete.is_some() && one.all.is_some());
        assert_eq!((&one.discrete, &one.all), (&other.discrete, &other.all));
        let moved = of(&[(0, digests(1, 2)), (1, digests(3, 9))]);
        assert_eq!(moved.discrete, one.discrete);
        assert_ne!(moved.all, one.all);
    }

    #[test]
    fn the_file_holds_one_line_per_photo_in_list_order() {
        let mut answers = Answers::default();
        answers.record(4, digests(0xab, 0xcd));
        answers.record(0, digests(1, 2));
        answers.record(0, digests(3, 2));
        let lines: Vec<serde_json::Value> = answers
            .json_lines()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let line = |index: usize, discrete: &str, all: &str, unstable: bool| {
            json!({
                "index": index,
                "discrete": discrete.repeat(32),
                "all": all.repeat(32),
                "unstable": unstable,
            })
        };
        assert_eq!(
            lines,
            [line(0, "01", "02", true), line(4, "ab", "cd", false)]
        );
    }
}
