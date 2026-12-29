//! A reference to a photo file the engine reads itself: a key under the landing zone, a source
//! root, a kept original, a kept video still or a poster rendition (the last three only under
//! `projects/`, see [`check_stored_source`]), and the claim the server made for the file.

use crate::claim::{ClaimMismatch, FileClaim};
use crate::imohash::ImoHash;
use crate::key::{KeyError, Root, check_stored_source, validate_key};

/// A validated local key with the claim for its file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRef {
    key: String,
    root: Root,
    claim: FileClaim,
    /// Whether the claim states the file's hash, or its size alone.
    hashed: bool,
}

impl FileRef {
    /// `key` must satisfy [`validate_key`] and name a local root (the landing zone or a source
    /// root) or a file a local store is read from ([`check_stored_source`]: a kept original, a
    /// kept video still or a poster rendition).
    ///
    /// # Errors
    ///
    /// [`KeyError::Invalid`] or [`KeyError::UnknownRoot`] from the key rule, and
    /// [`KeyError::NotLocal`] for any other key of a root that lives in the object store.
    pub fn new(key: &str, claim: FileClaim) -> Result<Self, KeyError> {
        let root = validate_key(key)?;
        if !root.is_local() && check_stored_source(key).is_err() {
            return Err(KeyError::NotLocal {
                key: key.to_owned(),
            });
        }
        Ok(Self {
            key: key.to_owned(),
            root,
            claim,
            hashed: true,
        })
    }

    /// The file at `key` with its size as the whole claim, under the key rules of [`FileRef::new`]:
    /// for a caller of the task layer that states no hash. Its [`FileRef::claim`] holds a hash of
    /// zeros, which no such file has, so whoever compares the two by hand refuses the file.
    ///
    /// # Errors
    ///
    /// As [`FileRef::new`].
    pub fn of_size(key: &str, size: u64) -> Result<Self, KeyError> {
        let claim = FileClaim {
            size,
            imohash: ImoHash::UNSTATED,
        };
        Ok(Self {
            hashed: false,
            ..Self::new(key, claim)?
        })
    }

    /// Whether `bytes` are the file the claim was made for.
    ///
    /// # Errors
    ///
    /// As [`FileClaim::check`]; a claim of the size alone fails for the size alone.
    pub fn check(&self, bytes: &[u8]) -> Result<(), ClaimMismatch> {
        if self.hashed {
            return self.claim.check(bytes);
        }
        let found = bytes.len() as u64;
        if found == self.claim.size {
            Ok(())
        } else {
            Err(ClaimMismatch::Size(found))
        }
    }

    /// The key: `landing/...`, `source/...` or a stored source under `projects/<project>/`.
    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The key's root: [`Root::Landing`], [`Root::Source`] or [`Root::Projects`] (a kept original,
    /// a kept video still or a poster rendition).
    #[must_use]
    pub fn root(&self) -> Root {
        self.root
    }

    /// What the server knows about the file's bytes.
    #[must_use]
    pub fn claim(&self) -> &FileClaim {
        &self.claim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn claim() -> FileClaim {
        FileClaim::of(b"abc")
    }

    #[test]
    fn a_landing_or_source_key_is_a_reference() {
        for (key, root) in [
            ("landing/7/x.0", Root::Landing),
            ("source/a.jpg", Root::Source),
        ] {
            let file = FileRef::new(key, claim()).unwrap();
            assert_eq!(
                (file.key(), file.root(), *file.claim()),
                (key, root, claim())
            );
        }
    }

    #[test]
    fn a_kept_original_is_a_reference_and_every_other_projects_key_is_not() {
        let hash = "ab".repeat(32);
        let original = format!("projects/12/originals/ab/{hash}");
        let file = FileRef::new(&original, claim()).unwrap();
        assert_eq!(
            (file.key(), file.root()),
            (original.as_str(), Root::Projects)
        );
        for key in [
            "projects/1/originals/ab/cd".to_owned(),
            format!("projects/12/derived/crops/{hash}"),
            format!("projects/12/originals/cd/{hash}"),
        ] {
            assert!(
                matches!(FileRef::new(&key, claim()), Err(KeyError::NotLocal { .. })),
                "{key}"
            );
        }
    }

    #[test]
    fn a_kept_video_still_and_a_poster_rendition_are_references() {
        let video = "0123456789abcdef0123456789abcdef";
        for key in [
            format!("projects/12/derived/video/{video}/stills/000012500.jpg"),
            format!("projects/12/derived/thumbs/{video}/grid_360.jpg"),
        ] {
            let file = FileRef::new(&key, claim()).unwrap();
            assert_eq!((file.key(), file.root()), (key.as_str(), Root::Projects));
        }
        for key in [
            format!("projects/12/derived/video/{video}/storyboard/0.jpg"),
            format!("projects/12/derived/crops/{video}/0123456789abcdef_0.jpg"),
            format!("projects/12/derived/video/{video}/stills/12500.jpg"),
        ] {
            assert!(
                matches!(FileRef::new(&key, claim()), Err(KeyError::NotLocal { .. })),
                "{key}"
            );
        }
    }

    #[test]
    fn an_object_store_key_a_bad_key_and_an_unknown_root_are_refused_each_its_way() {
        assert!(matches!(
            FileRef::new("models/a.onnx", claim()),
            Err(KeyError::NotLocal { .. })
        ));
        assert!(matches!(
            FileRef::new("source/../a", claim()),
            Err(KeyError::Invalid { .. })
        ));
        assert!(matches!(
            FileRef::new("upload/a", claim()),
            Err(KeyError::UnknownRoot { .. })
        ));
    }
}
