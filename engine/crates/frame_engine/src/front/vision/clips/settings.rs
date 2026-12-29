//! The settings of the clips: whether the engine takes any, and where one lies while it is analysed.

use std::path::{Component, PathBuf};

use crate::front::vision::plan::VisionError;
use crate::pyfmt::repr_str;
use crate::settings::{Env, refuse};

const CLIPS: &str = "OP_FRAME_ENGINE_CLIPS";
const CLIP_DIR: &str = "OP_FRAME_ENGINE_CLIP_DIR";
/// On the disk of the container: a folder in memory would hold a clip twice.
const DEFAULT_DIR: &str = "/var/tmp/op-frame-engine-clips";

/// Whether this engine takes clips.
///
/// # Errors
///
/// A switch position the engine does not know.
pub(in crate::front::vision) fn on(
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<bool, VisionError> {
    Ok(Env(lookup).boolean(CLIPS, false)?)
}

/// The scratch folder of the clips, written in one way: the video service takes no path with an empty part.
///
/// # Errors
///
/// A folder that is no absolute path, or one with a `.` or `..` in it.
pub(super) fn dir(lookup: &dyn Fn(&str) -> Option<String>) -> Result<PathBuf, VisionError> {
    let raw = Env(lookup).raw(CLIP_DIR);
    let path = PathBuf::from(raw.unwrap_or_else(|| DEFAULT_DIR.to_owned()));
    let mut parts = path.components();
    let plain = parts.clone().collect();
    let whole = parts.next() == Some(Component::RootDir)
        && parts.all(|part| matches!(part, Component::Normal(_)))
        && path.file_name().is_some();
    if !whole {
        let raw = repr_str(&path.to_string_lossy());
        refuse(format!("{CLIP_DIR}={raw}: not an absolute path"))?;
    }
    Ok(plain)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(name: &'static str, value: &'static str) -> impl Fn(&str) -> Option<String> {
        move |asked| (asked == name).then(|| value.to_owned())
    }

    #[test]
    fn clips_are_off_until_they_are_switched_on() {
        assert_eq!(on(&|_| None).ok(), Some(false));
        assert_eq!(on(&with(CLIPS, "true")).ok(), Some(true));
        assert!(on(&with(CLIPS, "perhaps")).is_err());
    }

    #[test]
    fn the_folder_is_an_absolute_path() {
        assert_eq!(dir(&|_| None).ok(), Some(PathBuf::from(DEFAULT_DIR)));
        let set = dir(&with(CLIP_DIR, "/data/clips"));
        assert_eq!(set.ok(), Some(PathBuf::from("/data/clips")));
        for odd in ["/data//clips", "/data/./clips", "//data/clips/"] {
            let set = dir(&with(CLIP_DIR, odd)).expect(odd);
            // two equal paths may be written in two ways
            assert_eq!(set.to_str(), Some("/data/clips"), "{odd}");
        }
        for wrong in ["clips", "/", "/data/../clips", "./clips"] {
            assert!(dir(&with(CLIP_DIR, wrong)).is_err(), "{wrong}");
        }
    }
}
