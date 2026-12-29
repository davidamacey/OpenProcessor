//! K1 and K2: a file named by key is the file the caller means, and the key begins with a whole mount
//! of the caller.

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::image_source::Source;
use op_vision_proto::v1beta1::{FileKey, ImageSource, Task};

use super::{Found, Verdict, image_tasks, looked, not_served};
use crate::context::{Context, refused};
use crate::wire::Call;

const MISSING_FILE: &str = "op-conformance-missing";
/// A key under no mount any caller has.
pub(super) const OUTSIDE: &str = "op-conformance-no-such-mount/file";

/// The file `key` names as a picture.
pub(super) fn key_of(key: String, size_bytes: i64) -> ImageSource {
    ImageSource {
        source: Some(Source::Key(FileKey {
            key,
            size_bytes,
            content_hash: String::new(),
        })),
    }
}

/// A call on the file `key` names.
fn named(context: &Context, task: Task, key: String, size_bytes: i64) -> Result<Call, String> {
    let mut call = context.sample(task, context.image()).ok_or("no sample")?;
    call.set_image(key_of(key, size_bytes));
    Ok(call)
}

pub(super) async fn k1(context: &Context) -> Found {
    let Some((key, size_bytes)) = context.inputs.key.clone() else {
        return Ok(not_served("no --key was given"));
    };
    let Some(task) = image_tasks(context).next() else {
        return Ok(looked(false));
    };
    let (folder, _) = key.rsplit_once('/').ok_or("the key names no mount")?;
    let right = named(context, task, key.clone(), size_bytes)?;
    context.answer(right).await?;
    let refusals = [
        (
            key.clone(),
            size_bytes + 1,
            Reason::SourceChanged,
            "a key with a wrong size",
        ),
        (
            format!("{folder}/{MISSING_FILE}"),
            size_bytes,
            Reason::SourceMissing,
            "a key with no file",
        ),
        (
            OUTSIDE.to_owned(),
            size_bytes,
            Reason::MountNotAllowed,
            "a key outside the mounts",
        ),
    ];
    for (key, size, reason, what) in refusals {
        let call = named(context, task, key, size)?;
        refused(context.send(call).await, reason, what)?;
    }
    Ok(Verdict::Passed)
}

pub(super) async fn k2(context: &Context) -> Found {
    let mounts = context
        .capabilities
        .caller
        .as_ref()
        .map_or(&[][..], |caller| caller.mounts.as_slice());
    let task = image_tasks(context).next();
    let (false, Some(task)) = (mounts.is_empty(), task) else {
        return Ok(not_served(
            "the caller has no mounts, or no image method is served",
        ));
    };
    if let Some((key, _)) = &context.inputs.key {
        let under = |mount: &String| {
            key.strip_prefix(mount.as_str())
                .is_some_and(|below| below.starts_with('/'))
        };
        if !mounts.iter().any(under) {
            return Err(format!("--key {key} is under none of Caller.mounts"));
        }
    }
    for mount in mounts {
        if mount.split('/').any(|part| matches!(part, "" | "." | "..")) {
            return Err(format!("the mount {mount:?} cannot begin a key"));
        }
        let keys = [
            (format!("{mount}/{MISSING_FILE}"), Reason::SourceMissing),
            (
                format!("{mount}-op-conformance/{MISSING_FILE}"),
                Reason::MountNotAllowed,
            ),
            (
                format!("op-conformance/{mount}/{MISSING_FILE}"),
                Reason::MountNotAllowed,
            ),
        ];
        for (key, reason) in keys {
            let what = format!("the key {key}");
            let call = named(context, task, key, 1)?;
            refused(context.send(call).await, reason, &what)?;
        }
    }
    Ok(Verdict::Passed)
}
