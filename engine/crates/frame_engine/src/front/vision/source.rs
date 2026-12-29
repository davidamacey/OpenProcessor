//! The picture of a call: its bytes, or a file named by key. A key is judged by its text and the
//! caller's mounts before anything looks at a disk, so a key outside them answers the same whether the
//! file is there or not.

use op_local_file::imohash::ImoHash;
use op_local_file::{FileClaim, FileRef, KeyError, Root, validate_key};
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::image_source::Source;
use op_vision_proto::v1beta1::{FileKey, ImageSource};
use op_vision_server::clients::Caller;
use op_vision_server::refusal::Refusal;

use crate::pipeline::{ImageInput, Pipeline};
use crate::wire::source::check_source_project;

/// The input of the pipeline. The bytes stay the slice of the message they arrived in.
///
/// # Errors
///
/// A call without a picture, or a key that is malformed, outside the caller's mounts or under a
/// folder this engine was not given.
pub(super) fn of<P: Pipeline>(
    image: Option<ImageSource>,
    caller: &Caller,
    pipeline: &P,
) -> Result<ImageInput, Refusal> {
    match image.and_then(|image| image.source) {
        None => Err(Refusal::new(Reason::RequestMalformed).field("image")),
        Some(Source::Content(bytes)) if bytes.is_empty() => {
            Err(Refusal::new(Reason::ImageCorrupt).field("image.content"))
        }
        Some(Source::Content(bytes)) => Ok(ImageInput::Bytes(bytes)),
        Some(Source::Key(key)) => file_of(&key, caller, pipeline).map(ImageInput::File),
    }
}

fn file_of<P: Pipeline>(key: &FileKey, caller: &Caller, pipeline: &P) -> Result<FileRef, Refusal> {
    let malformed = |field: &str| Refusal::new(Reason::RequestMalformed).field(field);
    if matches!(validate_key(&key.key), Err(KeyError::Invalid { .. })) {
        return Err(malformed("image.key.key"));
    }
    if !caller.may_read(&key.key) {
        return Err(Refusal::new(Reason::MountNotAllowed).field("image.key.key"));
    }
    let size = u64::try_from(key.size_bytes).map_err(|_| malformed("image.key.size_bytes"))?;
    let named = if key.content_hash.is_empty() {
        FileRef::of_size(&key.key, size)
    } else {
        let imohash = ImoHash::from_hex(&key.content_hash)
            .ok_or_else(|| malformed("image.key.content_hash"))?;
        FileRef::new(&key.key, FileClaim { size, imohash })
    };
    named
        .ok()
        .filter(|file| readable(file, pipeline))
        .ok_or_else(|| Refusal::new(Reason::SourceUnreadable).field("image.key.key"))
}

/// Whether the engine reads such a file for a call that writes nothing. No disk is looked at.
fn readable<P: Pipeline>(file: &FileRef, pipeline: &P) -> bool {
    check_source_project(file, None).is_ok() && pipeline.check_source(file).is_ok()
}

/// Whether the engine was given the folder `mount` begins with. No disk is looked at.
pub(super) fn is_served<P: Pipeline>(mount: &str, pipeline: &P) -> bool {
    let root = mount.split('/').next().unwrap_or(mount);
    let key = if root == Root::Projects.as_str() {
        // the one kind of file there that any call may read: a kept original
        format!("{root}/1/originals/00/{}", "00".repeat(32))
    } else {
        format!("{root}/x")
    };
    FileRef::of_size(&key, 1).is_ok_and(|file| readable(&file, pipeline))
}

#[cfg(test)]
mod tests {
    use op_vision_proto::v1beta1::DetectRequest;
    use prost::Message;

    use super::*;
    use crate::front::door;
    use crate::photo::read::KeyedRoots;
    use crate::stub::StubPipeline;

    #[test]
    fn a_picture_stays_in_the_message_it_came_in() {
        let sent = DetectRequest {
            image: Some(ImageSource {
                source: Some(Source::Content(vec![7; 4096].into())),
            }),
            ..DetectRequest::default()
        };
        let wire = bytes::Bytes::from(sent.encode_to_vec());
        let message = DetectRequest::decode(wire.clone()).expect("the message");
        let call = door::let_in(());
        let caller = door::caller(call.extensions()).expect("the local caller");
        let input = of(message.image, caller, &StubPipeline::new(None)).expect("a picture");
        let ImageInput::Bytes(picture) = input else {
            panic!("not the bytes of the message");
        };
        assert_eq!(picture.len(), 4096);
        assert!(wire.as_ptr_range().contains(&picture.as_ptr()));
    }

    #[test]
    fn a_mount_is_served_when_the_engine_has_its_folder() {
        let folder = tempfile::tempdir().expect("a folder");
        let root = Some(folder.path());
        let landing = KeyedRoots::new(root, None, 1 << 20).expect("a root");
        let store = landing.clone().with_store_root(root).expect("a store");
        let pipeline = StubPipeline::new(None).with_roots(landing);
        assert!(is_served("landing", &pipeline) && is_served("landing/phone", &pipeline));
        for not in ["source", "projects", "projects/7", "elsewhere", ""] {
            assert!(!is_served(not, &pipeline), "{not}");
        }
        let pipeline = StubPipeline::new(None).with_roots(store);
        assert!(is_served("projects", &pipeline) && is_served("projects/7", &pipeline));
    }
}
