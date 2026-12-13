//! The host replay of the tracker comparison (plan 14 section 7.1, level 2).
//!
//! Reads a capture (the JSONL one clip's detections and features make, section 7.1 level 1) and a
//! profile, runs [`ClassTrackers`] over it with no GPU and writes `MOTChallenge` text, so every arm
//! without the correlation filter replays from the same capture and the arms differ only in the
//! tracker and the encoder.
//!
//! ```text
//! replay_arms --profile PROFILE.toml --out DIR [--vectors] [--timing] CAPTURE.jsonl...
//! ```
//!
//! Per capture `NAME.jsonl`: `NAME.txt` (`MOTChallenge`: `frame,id,left,top,width,height,score,class`,
//! the class by name), with `--vectors` `NAME.vectors.jsonl` (one line per ended target that took a
//! feature: its track vector, FP16 base64) and with `--timing` `NAME.timing.csv` (`frame,live,nanos`:
//! the host tracker's time of each detector frame against the targets it held; not deterministic, so
//! it is a file of its own).
//!
//! Capture format: line 1 is `{"header": {"detector", "labels": [names], "face_class": id,
//! "encoders": {name: {"dim", "version"}}}}`; every other line is a frame `{"frame": n, "ran": bool
//! (default true), "detections": [{"box": [left, top, width, height], "class": name, "score",
//! "feats": {encoder name: FP16 little-endian base64}}]}`. A frame the detector skipped has
//! `"ran": false` and no detections. A class is named, never indexed; `face` is the face class.
//!
//! A group whose profile names an encoder the capture lacks, or one of another width than the
//! group's `reidFeatureSize`, is refused naming it.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use gpu_track::BBox;
use gpu_track::appearance::Feature;
use gpu_track::classes::{ClassTrackers, ClassesError};
use gpu_track::profile::{FACE_CLASS, Profile, ProfileError, Resolution};
use gpu_track::sort::Detection;
use gpu_track::visual::NoVisual;
use serde::Deserialize;

/// Why a capture could not be replayed.
#[derive(Debug, thiserror::Error)]
pub enum ReplayError {
    /// A line is not JSON of the capture format.
    #[error("line {line}: {message}")]
    Line {
        /// The 1-based line.
        line: usize,
        /// What is wrong.
        message: String,
    },
    /// The capture has no header line first.
    #[error("the capture has no header line")]
    NoHeader,
    /// A group's encoder is not in the capture.
    #[error("group `{group}` needs the encoder `{encoder}`, which the capture does not hold")]
    MissingEncoder {
        /// The group.
        group: String,
        /// The encoder the profile names.
        encoder: String,
    },
    /// A capture's feature width differs from the group's.
    #[error(
        "group `{group}`: encoder `{encoder}` has {captured} values in the capture, the tracker file says reidFeatureSize {configured}"
    )]
    FeatureWidth {
        /// The group.
        group: String,
        /// The encoder.
        encoder: String,
        /// The capture's width.
        captured: usize,
        /// The tracker file's width.
        configured: usize,
    },
    /// A detection's class is not one the header names.
    #[error("line {line}: class `{class}` is not one of the capture's labels or `face`")]
    UnknownClass {
        /// The 1-based line.
        line: usize,
        /// The class name.
        class: String,
    },
    /// A detection's feature is not FP16 base64 of the encoder's width.
    #[error("line {line}: the feature of `{encoder}` is not {dim} FP16 values in base64")]
    BadFeature {
        /// The 1-based line.
        line: usize,
        /// The encoder.
        encoder: String,
        /// The expected width.
        dim: usize,
    },
    /// The class table is refused.
    #[error(transparent)]
    Classes(#[from] ClassesError),
    /// The profile cannot be resolved against the capture's labels.
    #[error(transparent)]
    Profile(#[from] ProfileError),
    /// The trackers refused a frame.
    #[error("line {line}: {message}")]
    Step {
        /// The 1-based line.
        line: usize,
        /// The refusal.
        message: String,
    },
}

/// What to write besides the `MOTChallenge` text.
#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// The track vectors of ended targets.
    pub vectors: bool,
    /// The host tracker time of each detector frame.
    pub timing: bool,
}

/// The files of one replayed clip, as text.
#[derive(Debug, Default)]
pub struct Replayed {
    /// `MOTChallenge` lines.
    pub mot: String,
    /// Track vector lines, with [`Options::vectors`].
    pub vectors: Option<String>,
    /// Timing lines, with [`Options::timing`].
    pub timing: Option<String>,
}

#[derive(Deserialize)]
struct Line {
    header: Option<Header>,
    frame: Option<u64>,
    #[serde(default = "yes")]
    ran: bool,
    #[serde(default)]
    detections: Vec<Det>,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct Header {
    labels: Vec<String>,
    face_class: i32,
    encoders: BTreeMap<String, EncoderInfo>,
}

#[derive(Deserialize)]
struct EncoderInfo {
    dim: usize,
}

#[derive(Deserialize)]
struct Det {
    r#box: [f32; 4],
    class: String,
    score: f32,
    #[serde(default)]
    feats: BTreeMap<String, String>,
}

fn decode_feature(text: &str, dim: usize) -> Option<Feature> {
    let bytes = STANDARD.decode(text).ok()?;
    if bytes.len() != dim * 2 {
        return None;
    }
    let values = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| half::f16::from_le_bytes(b).to_f32())
        .collect();
    Feature::new(values, dim).ok()
}

fn encode_feature(feature: &Feature) -> String {
    let bytes: Vec<u8> = feature
        .as_slice()
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    STANDARD.encode(bytes)
}

/// Checks that every group's encoder is in the capture, at the width the group's tracker file says.
fn check_encoders(profile: &Profile, header: &Header) -> Result<(), ReplayError> {
    for group in profile.groups() {
        let Some(encoder) = &group.reid else { continue };
        let info = header
            .encoders
            .get(encoder)
            .ok_or_else(|| ReplayError::MissingEncoder {
                group: group.name.clone(),
                encoder: encoder.clone(),
            })?;
        let configured = group.tracker.reid.feature_size;
        if info.dim != configured {
            return Err(ReplayError::FeatureWidth {
                group: group.name.clone(),
                encoder: encoder.clone(),
                captured: info.dim,
                configured,
            });
        }
    }
    Ok(())
}

/// The state of one clip's replay.
struct Run<'a> {
    profile: &'a Profile,
    header: Header,
    resolution: Resolution,
    trackers: ClassTrackers,
    clip: &'a str,
    out: Replayed,
}

impl Run<'_> {
    /// The encoder (name and width) that makes the feature of a detection of `class_id`.
    fn encoder_of(&self, class_id: i32) -> Option<(&str, usize)> {
        let group = if class_id == self.header.face_class {
            self.resolution.face_group
        } else {
            *self
                .resolution
                .label_groups
                .get(usize::try_from(class_id).ok()?)?
        };
        let name = self.profile.groups()[group].reid.as_deref()?;
        Some((name, self.header.encoders[name].dim))
    }

    fn class_name(&self, class_id: i32) -> &str {
        usize::try_from(class_id)
            .ok()
            .and_then(|i| self.header.labels.get(i))
            .map_or(FACE_CLASS, String::as_str)
    }

    /// The tracker's detections of a frame line and each one's feature.
    fn detections(
        &self,
        number: usize,
        line: &Line,
    ) -> Result<(Vec<Detection>, Vec<Option<Feature>>), ReplayError> {
        let mut detections = Vec::with_capacity(line.detections.len());
        let mut features = Vec::with_capacity(line.detections.len());
        for det in &line.detections {
            let class_id = if det.class == FACE_CLASS {
                self.header.face_class
            } else {
                let at = self.header.labels.iter().position(|l| *l == det.class);
                at.and_then(|i| i32::try_from(i).ok())
                    .ok_or_else(|| ReplayError::UnknownClass {
                        line: number,
                        class: det.class.clone(),
                    })?
            };
            let [l, t, w, h] = det.r#box;
            detections.push(Detection {
                bbox: BBox::new(l, t, w, h),
                class_id,
                confidence: det.score,
            });
            let feature = match self.encoder_of(class_id) {
                Some((name, dim)) => det
                    .feats
                    .get(name)
                    .map(|text| {
                        decode_feature(text, dim).ok_or_else(|| ReplayError::BadFeature {
                            line: number,
                            encoder: name.into(),
                            dim,
                        })
                    })
                    .transpose()?,
                None => None,
            };
            features.push(feature);
        }
        Ok((detections, features))
    }

    /// One frame line through the trackers, its output appended.
    fn frame(&mut self, number: usize, text: &str) -> Result<(), ReplayError> {
        let line = parse_line(number, text)?;
        let frame = line.frame.ok_or_else(|| ReplayError::Line {
            line: number,
            message: "a frame line has no `frame`".into(),
        })?;
        let (detections, features) = self.detections(number, &line)?;
        let started = Instant::now();
        let result = if line.ran {
            let mut visuals: Vec<Option<NoVisual>> =
                self.profile.groups().iter().map(|_| None).collect();
            self.trackers
                .step_with(&detections, features, |_| true, &mut visuals)
                .map_err(|e| ReplayError::Step {
                    line: number,
                    message: format!("{e:?}"),
                })?
        } else {
            self.trackers.step_predict_only()
        };
        let nanos = started.elapsed().as_nanos();
        for r in &result.reports {
            let [l, t, w, h] = [r.bbox.left, r.bbox.top, r.bbox.width, r.bbox.height];
            let class = self.class_name(r.class_id).to_owned();
            let _ = writeln!(
                self.out.mot,
                "{frame},{},{l:.2},{t:.2},{w:.2},{h:.2},{:.4},{class}",
                r.id, r.confidence
            );
        }
        if let Some(vectors) = &mut self.out.vectors {
            for (id, feature) in &result.ended_appearance {
                let _ = writeln!(
                    vectors,
                    "{}",
                    serde_json::json!({
                        "clip": self.clip, "id": id, "frame": frame, "dim": feature.dim(),
                        "fp16": encode_feature(feature),
                    })
                );
            }
        }
        if let Some(timing) = &mut self.out.timing
            && line.ran
        {
            let _ = writeln!(timing, "{frame},{},{nanos}", self.trackers.live());
        }
        Ok(())
    }
}

/// Replays one capture's text through the trackers of `profile`.
///
/// # Errors
/// [`ReplayError`] for a malformed capture, an encoder the capture lacks, or a frame the trackers refuse.
pub fn replay(
    capture: &str,
    clip: &str,
    profile: &Profile,
    options: Options,
) -> Result<Replayed, ReplayError> {
    let mut lines = capture
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty());
    let (_, first) = lines.next().ok_or(ReplayError::NoHeader)?;
    let header = parse_line(1, first)?.header.ok_or(ReplayError::NoHeader)?;
    check_encoders(profile, &header)?;
    let mut run = Run {
        profile,
        trackers: ClassTrackers::new(profile, &header.labels, header.face_class)?,
        resolution: profile.resolve(&header.labels)?,
        header,
        clip,
        out: Replayed {
            vectors: options.vectors.then(String::new),
            timing: options.timing.then(|| String::from("frame,live,nanos\n")),
            ..Replayed::default()
        },
    };
    for (index, text) in lines {
        run.frame(index + 1, text)?;
    }
    Ok(run.out)
}

fn parse_line(number: usize, text: &str) -> Result<Line, ReplayError> {
    serde_json::from_str(text).map_err(|e| ReplayError::Line {
        line: number,
        message: e.to_string(),
    })
}

struct Args {
    profile: PathBuf,
    out: PathBuf,
    options: Options,
    captures: Vec<PathBuf>,
}

fn parse_args(args: impl Iterator<Item = String>) -> Result<Args, String> {
    let (mut profile, mut out) = (None, None);
    let mut options = Options::default();
    let mut captures = Vec::new();
    let mut args = args;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--profile" => profile = args.next().map(PathBuf::from),
            "--out" => out = args.next().map(PathBuf::from),
            "--vectors" => options.vectors = true,
            "--timing" => options.timing = true,
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            _ => captures.push(PathBuf::from(arg)),
        }
    }
    if captures.is_empty() {
        return Err("no capture given".into());
    }
    Ok(Args {
        profile: profile.ok_or("--profile is required")?,
        out: out.ok_or("--out is required")?,
        options,
        captures,
    })
}

fn run(args: &Args) -> Result<(), String> {
    let profile = Profile::from_file(&args.profile).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&args.out).map_err(|e| e.to_string())?;
    for path in &args.captures {
        let clip = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("{}: no file name", path.display()))?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let replayed = replay(&text, clip, &profile, args.options)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let write = |suffix: &str, body: &str| {
            let file = args.out.join(format!("{clip}{suffix}"));
            std::fs::write(&file, body).map_err(|e| format!("{}: {e}", file.display()))
        };
        write(".txt", &replayed.mot)?;
        if let Some(body) = &replayed.vectors {
            write(".vectors.jsonl", body)?;
        }
        if let Some(body) = &replayed.timing {
            write(".timing.csv", body)?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match parse_args(std::env::args().skip(1)).and_then(|a| run(&a)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("replay_arms: {message}");
            ExitCode::from(2)
        }
    }
}
