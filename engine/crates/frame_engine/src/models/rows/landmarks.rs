//! The two models of MediaPipe's Face Landmarker as [`Forward`]s: the landmarker answers the 478
//! landmarks and the face-presence probability of each crop, the blendshape model answers the two
//! expression scores of each face, `eyes_closed` and `smile`, reduced by the score names of its manifest
//! (never by index): `eyes_closed = min(eyeBlinkLeft, eyeBlinkRight)`, `smile = mean(mouthSmileLeft,
//! mouthSmileRight)`. `*Left` and `*Right` refer to the subject's face (the model card), so nothing is
//! mirrored.

use faces_rs::blendshape::points::INPUT_VALUES;
use faces_rs::facemesh::{LANDMARK_VALUES, Mesh, OUTPUT_CHANNELS};
use gpu_runtime::Fault;

use super::{RowsRun, run_batch};
use crate::models::job::{InferJob, Outputs};
use crate::models::wired::{Forward, dim, fp32};

/// The landmarker's output of landmark values `[n, 1434]`: x, y, z of each of 478 points, in pixels
/// of the 256 x 256 crop.
pub const LANDMARKS: &str = "landmarks";

/// The landmarker's output of presence probabilities `[n, 1]`.
pub const PRESENCE: &str = "presence";

/// The blendshape model's output `[n, 2]`: the `eyes_closed` and `smile` columns.
pub const EXPRESSIONS: &str = "expressions";

/// The columns of [`EXPRESSIONS`].
pub const COLUMNS: [&str; 2] = ["eyes_closed", "smile"];

/// The landmarker: landmarks and presence of every crop of every call.
pub struct LandmarkForward<R: RowsRun> {
    run: R,
}

impl<R: RowsRun> LandmarkForward<R> {
    /// The forward pass over `run`, the landmarker's session.
    pub fn new(run: R) -> Self {
        Self { run }
    }
}

impl<R: RowsRun> Forward for LandmarkForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let mut buffer = Vec::new();
        let cut = run_batch(&mut self.run, jobs, &mut buffer)?;
        if cut.row_len != OUTPUT_CHANNELS {
            return Err(Fault::Failed(format!(
                "a landmarker row has {} values, {OUTPUT_CHANNELS} expected",
                cut.row_len
            )));
        }
        cut.per_job
            .iter()
            .map(|&(n, rows)| {
                let (mut landmarks, mut presence) = (Vec::new(), Vec::new());
                for row in rows.chunks(OUTPUT_CHANNELS) {
                    let mesh = Mesh::split(row).map_err(Fault::Failed)?;
                    landmarks.extend_from_slice(mesh.landmarks);
                    presence.push(mesh.presence());
                }
                Ok(vec![
                    fp32(LANDMARKS, vec![dim(n), dim(LANDMARK_VALUES)], &landmarks),
                    fp32(PRESENCE, vec![dim(n), 1], &presence),
                ])
            })
            .collect()
    }
}

/// The columns of the blendshape model's scores that the two expression scores read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reduction {
    eyes: [usize; 2],
    smile: [usize; 2],
}

impl Reduction {
    /// The positions of `eyeBlinkLeft`, `eyeBlinkRight`, `mouthSmileLeft` and `mouthSmileRight` in
    /// `names`, the score names of the model in its order.
    ///
    /// # Errors
    ///
    /// A message naming a score the model does not have, or has twice.
    pub fn of(names: &[String]) -> Result<Self, String> {
        let at = |want: &str| -> Result<usize, String> {
            let mut found = names.iter().enumerate().filter(|(_, n)| *n == want);
            match (found.next(), found.next()) {
                (Some((i, _)), None) => Ok(i),
                (None, _) => Err(format!("the blendshape model has no score {want}")),
                _ => Err(format!("the blendshape model has the score {want} twice")),
            }
        };
        Ok(Self {
            eyes: [at("eyeBlinkLeft")?, at("eyeBlinkRight")?],
            smile: [at("mouthSmileLeft")?, at("mouthSmileRight")?],
        })
    }

    /// `[eyes_closed, smile]` of one face's scores.
    #[must_use]
    pub fn of_scores(&self, scores: &[f32]) -> [f32; 2] {
        [
            scores[self.eyes[0]].min(scores[self.eyes[1]]),
            (scores[self.smile[0]] + scores[self.smile[1]]) / 2.0,
        ]
    }
}

/// The blendshape model: the two expression scores of every face of every call.
pub struct BlendshapeForward<R: RowsRun> {
    run: R,
    reduction: Reduction,
    scores: usize,
}

impl<R: RowsRun> BlendshapeForward<R> {
    /// The forward pass over `run`, the blendshape model's session, whose scores are named `names`.
    ///
    /// # Errors
    ///
    /// As [`Reduction::of`].
    pub fn new(run: R, names: &[String]) -> Result<Self, String> {
        Ok(Self {
            run,
            reduction: Reduction::of(names)?,
            scores: names.len(),
        })
    }
}

impl<R: RowsRun> Forward for BlendshapeForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let mut buffer = Vec::new();
        let cut = run_batch(&mut self.run, jobs, &mut buffer)?;
        if cut.row_len < self.scores {
            return Err(Fault::Failed(format!(
                "a blendshape row has {} values for {} scores",
                cut.row_len, self.scores
            )));
        }
        Ok(cut
            .per_job
            .iter()
            .map(|&(n, rows)| {
                let columns: Vec<f32> = rows
                    .chunks(cut.row_len)
                    .flat_map(|row| self.reduction.of_scores(&row[..self.scores]))
                    .collect();
                vec![fp32(EXPRESSIONS, vec![dim(n), 2], &columns)]
            })
            .collect())
    }
}

/// The bytes of the blendshape model's input for one face.
pub const INPUT_BYTES: usize = INPUT_VALUES * 4;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::wired::test_support::job_of;
    use faces_rs::facemesh::PRESENCE_CHANNEL;
    use gpu_nn::net::cuda::DeviceSource;

    /// A session answering `rows` whatever it is asked.
    struct Rows(Vec<f32>);

    impl RowsRun for Rows {
        fn rows(
            &mut self,
            _trailing: &[i64],
            _batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<Vec<f32>, Fault> {
            Ok(self.0.clone())
        }
    }

    fn names(order: &[(&str, usize)]) -> Vec<String> {
        let mut out = vec![String::from("_filler"); order.len()];
        for (name, at) in order {
            out[*at] = (*name).to_owned();
        }
        out
    }

    fn floats(t: &gpu_frame::OutputTensor) -> Vec<f32> {
        t.data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    #[test]
    fn the_reduction_reads_the_scores_by_name_in_any_order() {
        let scores = [0.9_f32, 0.2, 0.4, 0.6];
        let named = |order: [&str; 4]| {
            Reduction::of(&order.map(str::to_owned))
                .expect("every name")
                .of_scores(&scores)
        };
        // eyes_closed is the smaller blink, smile the mean of the two smiles
        assert_eq!(
            named([
                "eyeBlinkLeft",
                "eyeBlinkRight",
                "mouthSmileLeft",
                "mouthSmileRight"
            ]),
            [0.2, 0.5]
        );
        // the same scores under reordered names are other values
        assert_eq!(
            named([
                "mouthSmileRight",
                "eyeBlinkRight",
                "eyeBlinkLeft",
                "mouthSmileLeft"
            ]),
            [0.2, 0.75]
        );
    }

    #[test]
    fn a_missing_or_repeated_score_name_is_refused_by_name() {
        let all = names(&[
            ("eyeBlinkLeft", 0),
            ("eyeBlinkRight", 1),
            ("mouthSmileLeft", 2),
            ("mouthSmileRight", 3),
        ]);
        assert!(Reduction::of(&all).is_ok());
        let missing: Vec<String> = all[..3].to_vec();
        let err = Reduction::of(&missing).expect_err("a missing name");
        assert!(err.contains("mouthSmileRight"), "{err}");
        let mut twice = all;
        twice[3] = "eyeBlinkLeft".to_owned();
        let err = Reduction::of(&twice).expect_err("a repeated name");
        assert!(
            err.contains("eyeBlinkLeft") && err.contains("twice"),
            "{err}"
        );
    }

    #[test]
    fn the_blendshape_forward_answers_two_columns_a_face_and_drops_the_padding() {
        let names = names(&[
            ("mouthSmileRight", 0),
            ("eyeBlinkLeft", 1),
            ("mouthSmileLeft", 2),
            ("eyeBlinkRight", 3),
        ]);
        // two faces of 8 values (four scores, four padding values)
        let rows = vec![
            0.8, 0.3, 0.6, 0.1, 9.0, 9.0, 9.0, 9.0, //
            0.2, 0.5, 0.4, 0.7, 9.0, 9.0, 9.0, 9.0,
        ];
        let mut forward = BlendshapeForward::new(Rows(rows), &names).expect("a forward pass");
        let job = job_of(1, &[2, 4864], 0x1000);
        let out = forward.forward(&[&job]).expect("answers");
        assert_eq!(out[0][0].name, EXPRESSIONS);
        assert_eq!(out[0][0].shape, [2, 2]);
        let want = [0.1_f32, 0.7, 0.5, 0.3];
        for (got, want) in floats(&out[0][0]).iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{got} {want}");
        }
    }

    #[test]
    fn the_landmark_forward_answers_the_points_and_the_presence_probability() {
        let mut rows = vec![0.0_f32; 2 * OUTPUT_CHANNELS];
        rows[7] = 5.0;
        rows[PRESENCE_CHANNEL] = 0.0; // a logit of zero is a probability of one half
        rows[OUTPUT_CHANNELS + PRESENCE_CHANNEL] = 20.0;
        let mut forward = LandmarkForward::new(Rows(rows));
        let job = job_of(1, &[2, 3, 256, 256], 0x1000);
        let out = forward.forward(&[&job]).expect("answers");
        let (landmarks, presence) = (&out[0][0], &out[0][1]);
        assert_eq!(
            (landmarks.name.as_str(), landmarks.shape.clone()),
            (LANDMARKS, vec![2, 1434])
        );
        assert_eq!(
            (presence.name.as_str(), presence.shape.clone()),
            (PRESENCE, vec![2, 1])
        );
        assert_eq!(floats(landmarks)[7], 5.0);
        let p = floats(presence);
        assert!((p[0] - 0.5).abs() < 1e-6 && p[1] > 0.999_999, "{p:?}");
    }

    #[test]
    fn a_row_of_another_width_is_a_fault() {
        let mut forward = LandmarkForward::new(Rows(vec![0.0; 10]));
        let job = job_of(1, &[1, 3, 256, 256], 0x1000);
        assert!(matches!(forward.forward(&[&job]), Err(Fault::Failed(_))));
    }
}
