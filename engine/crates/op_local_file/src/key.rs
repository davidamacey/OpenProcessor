//! The rule a storage key must satisfy (plan 18 section 4.3) and the errors of a key.
//!
//! A key is `/`-separated, relative, and its first segment is a [`Root`]. The rule is the one
//! `object_store::path::Path::parse` applies (no empty segment, no `.` or `..`, no control
//! character) with three more refusals so that what a record stores and what the object store
//! sees are the same string: no leading or trailing `/`, no backslash, and a root with nothing
//! under it is no object. `op_storage` relies on this being at least as strict as `Path::parse`
//! and checks it by a property test.

use std::error::Error;
use std::fmt;
use std::io;

/// The first segment of a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Root {
    /// The landing zone on local fast disk (never in the object store).
    Landing,
    /// Source roots read in place; never written or erased.
    Source,
    /// Everything a project owns in the object store.
    Projects,
    /// Models.
    Models,
    /// Bake-off results.
    BakeoffResults,
    /// Caches.
    Cache,
}

impl Root {
    /// Every root, in the order of the key layout.
    pub const ALL: [Self; 6] = [
        Self::Landing,
        Self::Source,
        Self::Projects,
        Self::Models,
        Self::BakeoffResults,
        Self::Cache,
    ];

    /// The key segment of this root.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Landing => "landing",
            Self::Source => "source",
            Self::Projects => "projects",
            Self::Models => "models",
            Self::BakeoffResults => "bakeoff_results",
            Self::Cache => "cache",
        }
    }

    /// Whether keys under this root name a file on a local disk (the landing zone and the source
    /// roots); every other root lives in the object store.
    #[must_use]
    pub fn is_local(self) -> bool {
        matches!(self, Self::Landing | Self::Source)
    }

    fn from_segment(segment: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|r| r.as_str() == segment)
    }
}

/// Why a storage key was refused or could not be turned into a local path.
#[derive(Debug)]
pub enum KeyError {
    /// The key is not a valid key: empty, a leading or trailing `/`, an empty segment, `.` or
    /// `..`, a control character or a backslash, or a root with nothing under it.
    Invalid {
        /// The key as given.
        key: String,
        /// What is wrong with it.
        reason: String,
    },
    /// The first segment is not one of the roots of the key layout.
    UnknownRoot {
        /// The key as given.
        key: String,
    },
    /// The key's root has no local directory, so it cannot be turned into a path.
    NotLocal {
        /// The key as given.
        key: String,
    },
    /// The key resolves to a place outside its root (for example through a symlink).
    OutsideRoot {
        /// The key as given.
        key: String,
    },
    /// The key is not the key of a kept original,
    /// `projects/<project>/originals/<xx>/<sha256>` (see [`check_original`]).
    NotAnOriginal {
        /// The key as given.
        key: String,
    },
    /// The key is none of the three files a local store may be read as a photo from: a kept
    /// original, a kept video still or a poster rendition (see [`check_stored_source`]).
    NotAStoredSource {
        /// The key as given.
        key: String,
    },
    /// The key's path could not be resolved on disk (it does not exist, or cannot be read).
    Unresolvable {
        /// The key as given.
        key: String,
        /// The operating system's answer.
        source: io::Error,
    },
}

impl fmt::Display for KeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { key, reason } => write!(f, "storage key {key:?} is invalid: {reason}"),
            Self::UnknownRoot { key } => write!(f, "storage key {key:?} has an unknown root"),
            Self::NotLocal { key } => {
                write!(f, "storage key {key:?} is not under a local root")
            }
            Self::OutsideRoot { key } => {
                write!(f, "storage key {key:?} resolves outside its root")
            }
            Self::NotAnOriginal { key } => {
                write!(f, "storage key {key:?} is not the key of a kept original")
            }
            Self::NotAStoredSource { key } => {
                write!(
                    f,
                    "storage key {key:?} is not the key of a kept original, a kept video still or a poster rendition"
                )
            }
            Self::Unresolvable { key, source } => {
                write!(f, "storage key {key:?} cannot be resolved: {source}")
            }
        }
    }
}

impl Error for KeyError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Unresolvable { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Check `key` against the rule and name its root.
///
/// # Errors
///
/// [`KeyError::UnknownRoot`] when the first segment is not a root, [`KeyError::Invalid`] for
/// every other refusal.
pub fn validate_key(key: &str) -> Result<Root, KeyError> {
    let invalid = |reason: &str| KeyError::Invalid {
        key: key.to_owned(),
        reason: reason.to_owned(),
    };
    if key.is_empty() {
        return Err(invalid("a key must not be empty"));
    }
    if key.contains('\\') {
        return Err(invalid("a backslash is not allowed"));
    }
    if key.starts_with('/') || key.ends_with('/') {
        return Err(invalid("a leading or trailing '/' is not allowed"));
    }
    let (first, rest) = key.split_once('/').unwrap_or((key, ""));
    for segment in key.split('/') {
        if segment.is_empty() {
            return Err(invalid("an empty segment is not allowed"));
        }
        if segment == "." || segment == ".." {
            return Err(invalid("'.' and '..' are not allowed"));
        }
        if segment.chars().any(|c| c.is_ascii_control()) {
            return Err(invalid("a control character is not allowed"));
        }
    }
    let root = Root::from_segment(first).ok_or_else(|| KeyError::UnknownRoot {
        key: key.to_owned(),
    })?;
    if rest.is_empty() {
        return Err(invalid("a root with nothing under it is not an object"));
    }
    Ok(root)
}

/// Check that `key` is the key of a kept original, `projects/<project>/originals/<xx>/<sha256>`,
/// and answer its project key. The project is decimal digits with no sign and no leading zero
/// (`0` itself is allowed) that fit an `i64`; the hash is 64 lower-case hex characters and `<xx>`
/// is its first two.
///
/// # Errors
///
/// [`KeyError::NotAnOriginal`] for any other key.
pub fn check_original(key: &str) -> Result<i64, KeyError> {
    original_project(key).ok_or_else(|| KeyError::NotAnOriginal {
        key: key.to_owned(),
    })
}

fn original_project(key: &str) -> Option<i64> {
    let mut parts = key.split('/');
    let ("projects", project, "originals", prefix, hash, None) = (
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next(),
    ) else {
        return None;
    };
    (prefix.len() == 2 && hash.len() == 64 && lower_hex(hash) && hash.starts_with(prefix))
        .then(|| plain_project(project))
        .flatten()
}

/// The thumbnails a video's poster is read from, smallest first: the three renditions the photo
/// engine writes (`RENDITIONS` of `engine/crates/frame_engine/src/photo/derived_files.rs`, which a test
/// there checks against this list).
pub const POSTER_RENDITIONS: [&str; 3] = ["grid_360", "mid_720", "preview_1600"];

/// Check that `key` is a file a local store may be read as a photo from, and answer its project
/// key. Exactly three shapes, each with the project as in [`check_original`], and nothing else
/// (no other derived kind, no extra segment, no `..`, lower-case hex only):
///
/// - a kept original, `projects/<project>/originals/<xx>/<sha256>`;
/// - the kept still of a video frame,
///   `projects/<project>/derived/video/<32 hex>/stills/<9 digits>.jpg` (the frame a face was found
///   in, which the face is cut from);
/// - a rendition of the poster, `projects/<project>/derived/thumbs/<32 hex>/<rendition>.jpg` with
///   `<rendition>` one of [`POSTER_RENDITIONS`] (what the render of a video with no stored
///   rendition of its own is read from).
///
/// The rule only names the project; the caller compares it with the project it is bound to.
///
/// # Errors
///
/// [`KeyError::NotAStoredSource`] for any other key.
pub fn check_stored_source(key: &str) -> Result<i64, KeyError> {
    original_project(key)
        .or_else(|| video_still_project(key))
        .or_else(|| poster_project(key))
        .ok_or_else(|| KeyError::NotAStoredSource {
            key: key.to_owned(),
        })
}

/// Check that `key` is the kept still of a video frame,
/// `projects/<project>/derived/video/<32 hex>/stills/<9 digits>.jpg`, and answer its project key
/// (the project that owns the video). The one shape of [`check_stored_source`] that a copy into
/// another library may read besides a kept original: no poster rendition, no other derived file.
///
/// # Errors
///
/// [`KeyError::NotAStoredSource`] for any other key.
pub fn check_video_still(key: &str) -> Result<i64, KeyError> {
    video_still_project(key).ok_or_else(|| KeyError::NotAStoredSource {
        key: key.to_owned(),
    })
}

fn video_still_project(key: &str) -> Option<i64> {
    let mut parts = key.split('/');
    let ("projects", project, "derived", "video", video, "stills", file, None) = (
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next(),
    ) else {
        return None;
    };
    let ms = file.strip_suffix(".jpg")?;
    (video.len() == 32
        && lower_hex(video)
        && ms.len() == 9
        && ms.bytes().all(|b| b.is_ascii_digit()))
    .then(|| plain_project(project))
    .flatten()
}

fn poster_project(key: &str) -> Option<i64> {
    let mut parts = key.split('/');
    let ("projects", project, "derived", "thumbs", image, file, None) = (
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next(),
    ) else {
        return None;
    };
    let rendition = file.strip_suffix(".jpg")?;
    (image.len() == 32 && lower_hex(image) && POSTER_RENDITIONS.contains(&rendition))
        .then(|| plain_project(project))
        .flatten()
}

fn lower_hex(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A project key as the store writes it: decimal digits, no sign, no leading zero (`0` itself is
/// allowed), fitting an `i64`.
fn plain_project(project: &str) -> Option<i64> {
    let plain = !project.is_empty()
        && project.bytes().all(|b| b.is_ascii_digit())
        && (project == "0" || !project.starts_with('0'));
    if plain { project.parse().ok() } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_with_a_known_root_and_something_under_it_is_valid() {
        for root in Root::ALL {
            assert_eq!(validate_key(&format!("{}/x", root.as_str())).unwrap(), root);
        }
        assert_eq!(validate_key("source/trip/IMG 1.jpg").unwrap(), Root::Source);
    }

    #[test]
    fn what_could_leave_a_root_or_is_not_in_canonical_form_is_refused() {
        for bad in [
            "",
            "source",
            "source/",
            "/source/a",
            "source/a/",
            "source//a",
            "source/../a",
            "source/./a",
            "source/a/..",
            "source/a\\b",
            "source/a\0b",
            "source/a\nb",
            "source/a\x7fb",
            "projects/1/originals/../../x",
        ] {
            assert!(
                matches!(validate_key(bad), Err(KeyError::Invalid { .. })),
                "{bad:?} must be refused"
            );
        }
    }

    #[test]
    fn an_unknown_or_miscased_root_is_named_as_such() {
        for bad in ["upgrade/a", "Source/a", "sources/a"] {
            assert!(
                matches!(validate_key(bad), Err(KeyError::UnknownRoot { .. })),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn only_the_landing_zone_and_the_source_roots_are_local() {
        let local: Vec<_> = Root::ALL.into_iter().filter(|r| r.is_local()).collect();
        assert_eq!(local, [Root::Landing, Root::Source]);
    }

    const HASH: &str = "ab0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcd";

    #[test]
    fn the_key_of_a_kept_original_gives_its_project() {
        assert_eq!(
            check_original(&format!("projects/12/originals/ab/{HASH}")).unwrap(),
            12
        );
        assert_eq!(
            check_original(&format!("projects/0/originals/ab/{HASH}")).unwrap(),
            0
        );
        let top = format!("projects/{}/originals/ab/{HASH}", i64::MAX);
        assert_eq!(check_original(&top).unwrap(), i64::MAX);
    }

    #[test]
    fn every_other_key_is_not_an_original() {
        let over = format!("projects/{}/originals/ab/{HASH}", u64::MAX);
        let upper = format!("projects/1/originals/AB/{}", HASH.to_uppercase());
        let wrong_folder = format!("projects/1/originals/cd/{HASH}");
        let short = "projects/1/originals/ab/ab01".to_owned();
        let extension = format!("projects/1/originals/ab/{HASH}.jpg");
        let longer = format!("projects/1/originals/ab/{HASH}/x");
        let missing = format!("projects/1/originals/ab/{HASH}").replace("projects/1/", "projects/");
        for bad in [
            format!("projects/1/derived/crops/{HASH}"),
            format!("projects/1/originals/../x/{HASH}"),
            format!("projects/007/originals/ab/{HASH}"),
            format!("projects/+7/originals/ab/{HASH}"),
            format!("projects/-7/originals/ab/{HASH}"),
            format!("projects//originals/ab/{HASH}"),
            format!("landing/1/originals/ab/{HASH}"),
            over,
            upper,
            wrong_folder,
            short,
            extension,
            longer,
            missing,
            String::new(),
        ] {
            assert!(
                matches!(check_original(&bad), Err(KeyError::NotAnOriginal { .. })),
                "{bad:?} must be refused"
            );
        }
    }

    const VIDEO: &str = "0123456789abcdef0123456789abcdef";

    #[test]
    fn the_key_of_a_kept_video_still_gives_its_project() {
        for (key, project) in [
            (
                format!("projects/12/derived/video/{VIDEO}/stills/000012500.jpg"),
                12,
            ),
            (
                format!("projects/0/derived/video/{VIDEO}/stills/000000000.jpg"),
                0,
            ),
            (
                format!(
                    "projects/{}/derived/video/{VIDEO}/stills/999999999.jpg",
                    i64::MAX
                ),
                i64::MAX,
            ),
        ] {
            assert_eq!(check_stored_source(&key).unwrap(), project, "{key}");
        }
    }

    #[test]
    fn the_key_of_a_poster_rendition_gives_its_project() {
        for name in POSTER_RENDITIONS {
            let key = format!("projects/7/derived/thumbs/{VIDEO}/{name}.jpg");
            assert_eq!(check_stored_source(&key).unwrap(), 7, "{key}");
        }
    }

    #[test]
    fn the_key_of_a_kept_original_is_a_stored_source_too() {
        assert_eq!(
            check_stored_source(&format!("projects/12/originals/ab/{HASH}")).unwrap(),
            12
        );
    }

    #[test]
    fn a_near_miss_of_a_still_or_a_poster_is_no_stored_source() {
        let still = |folder: &str, video: &str, dir: &str, file: &str| {
            format!("projects/{folder}/derived/video/{video}/{dir}/{file}")
        };
        let video_upper = VIDEO.to_uppercase();
        let short = &VIDEO[..31];
        let long = format!("{VIDEO}0");
        for bad in [
            // another project's root, or a project that is not a plain number
            format!("projects/007/derived/video/{VIDEO}/stills/000012500.jpg"),
            format!("projects/-7/derived/video/{VIDEO}/stills/000012500.jpg"),
            format!("projects//derived/video/{VIDEO}/stills/000012500.jpg"),
            format!(
                "projects/{}/derived/video/{VIDEO}/stills/000012500.jpg",
                u64::MAX
            ),
            format!("landing/1/derived/video/{VIDEO}/stills/000012500.jpg"),
            format!("store/projects/1/derived/video/{VIDEO}/stills/000012500.jpg"),
            // a derived path that is not a still
            format!("projects/1/derived/video/{VIDEO}/storyboard/0.jpg"),
            format!("projects/1/derived/video/{VIDEO}/remux-3/remux.mp4"),
            format!("projects/1/derived/video/{VIDEO}/analysis-r1.mp4"),
            format!("projects/1/derived/crops/{VIDEO}/0123456789abcdef_0.jpg"),
            format!("projects/1/derived/exports/{VIDEO}/stills/000012500.jpg"),
            format!("projects/1/derived/thumbs/{VIDEO}/stills/000012500.jpg"),
            format!("projects/1/derived/thumbs/{VIDEO}/motion.mp4"),
            format!("projects/1/derived/thumbs/{VIDEO}/grid_999.jpg"),
            format!("projects/1/derived/thumbs/{VIDEO}/grid_360.png"),
            format!("projects/1/derived/thumbs/{VIDEO}/GRID_360.jpg"),
            format!("projects/1/derived/raw_previews/ab/{HASH}.jpg"),
            // extra or missing segments, parent steps, another extension
            still("1", VIDEO, "stills/extra", "000012500.jpg"),
            still("1", VIDEO, "stills", "000012500.jpg/"),
            still("1", VIDEO, "stills", "../000012500.jpg"),
            still("1", "..", "stills", "000012500.jpg"),
            format!("projects/1/derived/video/{VIDEO}/stills"),
            format!("projects/1/derived/video/{VIDEO}/000012500.jpg"),
            format!("projects/1/derived/thumbs/{VIDEO}/grid_360.jpg/x"),
            "projects/1/derived/thumbs/grid_360.jpg".to_owned(),
            still("1", VIDEO, "stills", "000012500.jpeg"),
            still("1", VIDEO, "stills", "000012500"),
            // the frame time is exactly nine digits
            still("1", VIDEO, "stills", "12500.jpg"),
            still("1", VIDEO, "stills", "0000125000.jpg"),
            still("1", VIDEO, "stills", "00001250a.jpg"),
            still("1", VIDEO, "stills", "-00012500.jpg"),
            // the video id is exactly 32 lower-case hex characters
            still("1", short, "stills", "000012500.jpg"),
            still("1", &long, "stills", "000012500.jpg"),
            still("1", &video_upper, "stills", "000012500.jpg"),
            still(
                "1",
                "0123456789abcdef0123456789abcdeg",
                "stills",
                "000012500.jpg",
            ),
            format!("projects/1/derived/thumbs/{short}/grid_360.jpg"),
            format!("projects/1/derived/thumbs/{video_upper}/grid_360.jpg"),
            String::new(),
        ] {
            assert!(
                matches!(
                    check_stored_source(&bad),
                    Err(KeyError::NotAStoredSource { .. })
                ),
                "{bad:?} must be refused"
            );
        }
    }

    #[test]
    fn a_video_still_check_takes_only_the_kept_still_of_a_frame() {
        assert_eq!(
            check_video_still(&format!(
                "projects/12/derived/video/{VIDEO}/stills/000012500.jpg"
            ))
            .unwrap(),
            12
        );
        for key in [
            format!("projects/1/originals/ab/{HASH}"),
            format!("projects/1/derived/thumbs/{VIDEO}/grid_360.jpg"),
            format!("projects/1/derived/video/{VIDEO}/stills/12500.jpg"),
            format!("projects/1/derived/video/{VIDEO}/analysis/000012500.jpg"),
            format!("projects/01/derived/video/{VIDEO}/stills/000012500.jpg"),
        ] {
            assert!(
                matches!(
                    check_video_still(&key),
                    Err(KeyError::NotAStoredSource { .. })
                ),
                "{key}"
            );
        }
    }

    #[test]
    fn an_original_check_refuses_a_still_and_a_poster() {
        for key in [
            format!("projects/1/derived/video/{VIDEO}/stills/000012500.jpg"),
            format!("projects/1/derived/thumbs/{VIDEO}/grid_360.jpg"),
        ] {
            assert!(
                matches!(check_original(&key), Err(KeyError::NotAnOriginal { .. })),
                "{key}"
            );
        }
    }

    #[test]
    fn the_folder_of_an_original_is_the_first_two_characters_of_its_hash() {
        let one = format!("projects/1/originals/a/{HASH}");
        assert!(check_original(&one).is_err());
        assert!(check_stored_source(&one).is_err());
    }
}
