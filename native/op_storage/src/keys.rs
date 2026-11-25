//! The key layout of plan 18 section 4.3: by project and content.
//!
//! A [`StorageKey`] is a `/`-separated relative key whose first segment is a root. The rule it
//! must satisfy is `op_local_file::validate_key`, the one copy the frame engine reads local
//! files by too; it is at least as strict as [`object_store::path::Path::parse`], so what is
//! stored in the record and what the object store sees are the same string.

use std::fmt;

use object_store::path::Path;
pub use op_local_file::Root;
use op_local_file::validate_key;
use uuid::Uuid;

use crate::error::KeyError;

/// The id of a project (not its slug, which can be renamed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ProjectId(pub i64);

impl fmt::Display for ProjectId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A photo's wire id: 32 lowercase hexadecimal characters. It names the photo's folders of
/// derived files, so a database key never appears in a store key.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ImageId(String);

impl ImageId {
    /// Validate a wire id.
    ///
    /// # Errors
    ///
    /// [`KeyError::Invalid`] when `id` is not 32 lowercase hexadecimal characters.
    pub fn parse(id: &str) -> Result<Self, KeyError> {
        if id.len() == 32 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            Ok(Self(id.to_owned()))
        } else {
            Err(KeyError::Invalid {
                key: id.to_owned(),
                reason: "an image id is 32 lowercase hexadecimal characters".to_owned(),
            })
        }
    }

    /// The id as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ImageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A SHA-256 digest. Displays as 64 lowercase hex characters.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ContentHash(pub [u8; 32]);

impl ContentHash {
    /// The first two hex characters, the directory level of the layout.
    #[must_use]
    pub fn prefix(&self) -> String {
        format!("{:02x}", self.0[0])
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

impl fmt::Debug for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ContentHash({self})")
    }
}

/// The kinds of derived file (plan 18 section 4.3). Derived files are deleted by prefix and
/// crops and thumbnails are a cache that can be made again from the original.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DerivedKind {
    /// Crops of detected objects.
    Crops,
    /// Thumbnails of photos.
    Thumbs,
    /// Exports.
    Exports,
    /// Training copies.
    Training,
    /// Holdout snapshots.
    Snapshots,
    /// Playable versions of a library video (prepared by the media workers).
    Video,
    /// Exported XMP sidecar copies of edited photos' metadata.
    Sidecars,
    /// The JPEG a camera RAW carries inside it, kept once per RAW content
    /// ([`StorageKey::raw_preview`]).
    RawPreviews,
}

impl DerivedKind {
    /// The key segment of this kind.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Crops => "crops",
            Self::Thumbs => "thumbs",
            Self::Exports => "exports",
            Self::Training => "training",
            Self::Snapshots => "snapshots",
            Self::Video => "video",
            Self::Sidecars => "sidecars",
            Self::RawPreviews => "raw_previews",
        }
    }
}

/// A validated storage key, or a prefix of keys (for delete by prefix).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StorageKey {
    path: Path,
    root: Root,
}

impl StorageKey {
    /// Validate `key`: a known root, then at least one more segment, every segment a legal path
    /// part, no leading or trailing `/`, no backslash.
    ///
    /// # Errors
    ///
    /// [`KeyError::UnknownRoot`] when the first segment is not a root, [`KeyError::Invalid`] for
    /// every other refusal.
    pub fn parse(key: &str) -> Result<Self, KeyError> {
        let root = validate_key(key)?;
        // `validate_key` is at least as strict as `Path::parse`; the property test in
        // `tests/key_resolution.rs` holds it to that
        let path = Path::parse(key).map_err(|e| KeyError::Invalid {
            key: key.to_owned(),
            reason: e.to_string(),
        })?;
        Ok(Self { path, root })
    }

    /// The original of an upload: `projects/<project>/originals/<sha256[0:2]>/<sha256>`.
    #[must_use]
    pub fn original(project: ProjectId, hash: &ContentHash) -> Self {
        Self::from_safe_parts(
            Root::Projects,
            [
                project.to_string(),
                "originals".to_owned(),
                hash.prefix(),
                hash.to_string(),
            ],
        )
    }

    /// A derived file: `projects/<project>/derived/<kind>/<image id>/<name>`. `name` may hold
    /// `/` to make folders.
    ///
    /// # Errors
    ///
    /// [`KeyError::Invalid`] when `name` is empty or has an illegal segment.
    pub fn derived(
        project: ProjectId,
        kind: DerivedKind,
        image: &ImageId,
        name: &str,
    ) -> Result<Self, KeyError> {
        Self::parse(&format!(
            "projects/{project}/derived/{}/{image}/{name}",
            kind.as_str()
        ))
    }

    /// The embedded JPEG of a camera RAW:
    /// `projects/<project>/derived/raw_previews/<sha256[0:2]>/<sha256>.jpg`, keyed by the content
    /// of the RAW (as an original is), so one RAW has one preview however many times it is read.
    /// It has no image id: it is made before the photo has a row and erased through its path.
    #[must_use]
    pub fn raw_preview(project: ProjectId, raw: &ContentHash) -> Self {
        Self::from_safe_parts(
            Root::Projects,
            [
                project.to_string(),
                "derived".to_owned(),
                DerivedKind::RawPreviews.as_str().to_owned(),
                raw.prefix(),
                format!("{raw}.jpg"),
            ],
        )
    }

    /// The prefix of every original of a project: `projects/<project>/originals`.
    #[must_use]
    pub fn originals_prefix(project: ProjectId) -> Self {
        Self::from_safe_parts(
            Root::Projects,
            [project.to_string(), "originals".to_owned()],
        )
    }

    /// The prefix of every derived file of one kind of one photo:
    /// `projects/<project>/derived/<kind>/<image id>`. Delete by prefix covers whole path
    /// segments, so one photo's folder never covers another's.
    #[must_use]
    pub fn derived_prefix(project: ProjectId, kind: DerivedKind, image: &ImageId) -> Self {
        Self::from_safe_parts(
            Root::Projects,
            [
                project.to_string(),
                "derived".to_owned(),
                kind.as_str().to_owned(),
                image.to_string(),
            ],
        )
    }

    /// A file under a source root, read in place: `source/<rel>`.
    ///
    /// # Errors
    ///
    /// [`KeyError::Invalid`] when `rel` is empty or has an illegal segment.
    pub fn source(rel: &str) -> Result<Self, KeyError> {
        Self::parse(&format!("source/{rel}"))
    }

    /// A photo in the landing zone: `landing/<project>/<sha256>.<upload_id>.<index>`. The name
    /// carries the content and the part it came from, so no two parts ever share a landing file.
    #[must_use]
    pub fn landing(project: ProjectId, hash: &ContentHash, upload_id: Uuid, index: u32) -> Self {
        Self::from_safe_parts(
            Root::Landing,
            [project.to_string(), format!("{hash}.{upload_id}.{index}")],
        )
    }

    fn from_safe_parts(root: Root, parts: impl IntoIterator<Item = String>) -> Self {
        let path = std::iter::once(root.as_str().to_owned())
            .chain(parts)
            .collect();
        Self { path, root }
    }

    /// The root this key is under.
    #[must_use]
    pub fn root(&self) -> Root {
        self.root
    }

    /// The key as a string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.path.as_ref()
    }

    /// The key as an object store path.
    #[must_use]
    pub fn as_path(&self) -> &Path {
        &self.path
    }

    /// The segments under the root.
    pub fn segments(&self) -> impl Iterator<Item = &str> {
        self.as_str().split('/').skip(1)
    }
}

impl fmt::Display for StorageKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGE: &str = "0123456789abcdef0123456789abcdef";

    fn image() -> ImageId {
        ImageId::parse(IMAGE).unwrap()
    }

    fn hash() -> ContentHash {
        let mut b = [0u8; 32];
        b[0] = 0xab;
        b[31] = 0x01;
        ContentHash(b)
    }

    #[test]
    fn the_original_key_is_by_project_id_and_content() {
        let key = StorageKey::original(ProjectId(7), &hash());
        let h = hash().to_string();
        assert_eq!(key.as_str(), format!("projects/7/originals/ab/{h}"));
        assert_eq!(key.root(), Root::Projects);
        assert_eq!(h.len(), 64);
    }

    #[test]
    fn the_landing_key_names_project_content_and_the_part() {
        let upload = Uuid::from_u128(0xabc);
        let key = StorageKey::landing(ProjectId(7), &hash(), upload, 3);
        assert_eq!(key.as_str(), format!("landing/7/{}.{upload}.3", hash()));
        assert_eq!(key.root(), Root::Landing);
        assert_eq!(StorageKey::parse(key.as_str()).unwrap(), key);
    }

    #[test]
    fn derived_and_source_keys_follow_the_layout() {
        let d =
            StorageKey::derived(ProjectId(3), DerivedKind::Thumbs, &image(), "256.jpg").unwrap();
        assert_eq!(
            d.as_str(),
            format!("projects/3/derived/thumbs/{IMAGE}/256.jpg")
        );
        let d = StorageKey::derived(ProjectId(3), DerivedKind::Crops, &image(), "a/b.jpg").unwrap();
        assert_eq!(
            d.as_str(),
            format!("projects/3/derived/crops/{IMAGE}/a/b.jpg")
        );
        let s = StorageKey::source("trip/IMG_1.jpg").unwrap();
        assert_eq!(s.as_str(), "source/trip/IMG_1.jpg");
        assert_eq!(s.root(), Root::Source);
        assert_eq!(s.segments().collect::<Vec<_>>(), ["trip", "IMG_1.jpg"]);
    }

    #[test]
    fn the_derived_prefix_is_the_folder_of_one_photo_and_kind() {
        let p = StorageKey::derived_prefix(ProjectId(3), DerivedKind::Thumbs, &image());
        assert_eq!(p.as_str(), format!("projects/3/derived/thumbs/{IMAGE}"));
        let d =
            StorageKey::derived(ProjectId(3), DerivedKind::Thumbs, &image(), "256.jpg").unwrap();
        assert!(d.as_str().starts_with(&format!("{p}/")));
    }

    #[test]
    fn every_derived_kind_has_its_own_segment() {
        let names: Vec<_> = [
            DerivedKind::Crops,
            DerivedKind::Thumbs,
            DerivedKind::Exports,
            DerivedKind::Training,
            DerivedKind::Snapshots,
            DerivedKind::Video,
            DerivedKind::Sidecars,
            DerivedKind::RawPreviews,
        ]
        .map(DerivedKind::as_str)
        .into();
        assert_eq!(
            names,
            [
                "crops",
                "thumbs",
                "exports",
                "training",
                "snapshots",
                "video",
                "sidecars",
                "raw_previews"
            ]
        );
    }

    #[test]
    fn the_raw_preview_key_is_by_project_and_the_content_of_the_raw() {
        let key = StorageKey::raw_preview(ProjectId(7), &hash());
        let h = hash().to_string();
        assert_eq!(
            key.as_str(),
            format!("projects/7/derived/raw_previews/ab/{h}.jpg")
        );
        assert_eq!(key.root(), Root::Projects);
        assert_eq!(StorageKey::parse(key.as_str()).unwrap(), key);
    }

    #[test]
    fn parse_refuses_an_unknown_root_and_accepts_every_known_one() {
        assert!(matches!(
            StorageKey::parse("upgrade/a"),
            Err(KeyError::UnknownRoot { .. })
        ));
        assert!(matches!(
            StorageKey::parse("Source/a"),
            Err(KeyError::UnknownRoot { .. })
        ));
        for root in Root::ALL {
            let key = StorageKey::parse(&format!("{}/x", root.as_str())).unwrap();
            assert_eq!(key.root(), root);
        }
    }

    #[test]
    fn constructors_refuse_a_name_that_leaves_its_folder() {
        assert!(StorageKey::source("../etc/passwd").is_err());
        assert!(StorageKey::source("").is_err());
        assert!(StorageKey::source("a//b").is_err());
        assert!(StorageKey::derived(ProjectId(1), DerivedKind::Crops, &image(), "../x").is_err());
        assert!(StorageKey::derived(ProjectId(1), DerivedKind::Crops, &image(), "").is_err());
    }

    #[test]
    fn an_image_id_is_32_lowercase_hex_characters_and_nothing_else() {
        assert_eq!(image().as_str(), IMAGE);
        for bad in [
            "",
            "42",
            "0123456789ABCDEF0123456789ABCDEF",
            "0123456789abcdef0123456789abcde",
            "0123456789abcdef0123456789abcdef0",
            "0123456789abcdef0123456789abcde/",
            "../23456789abcdef0123456789abcdef",
            "0123456789abcdef0123456789abcdeg",
        ] {
            assert!(
                matches!(ImageId::parse(bad), Err(KeyError::Invalid { .. })),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn a_parsed_key_prints_as_it_was_given() {
        let text = "projects/1/derived/crops/5/x.jpg";
        assert_eq!(StorageKey::parse(text).unwrap().to_string(), text);
    }
}
