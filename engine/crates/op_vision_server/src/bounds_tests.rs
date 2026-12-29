//! The "bounds everywhere" gate. The paths come from the proto's own field list, so a field added
//! to a request message without a ceiling, or a ceiling the walk never applies, fails here.

use std::collections::BTreeSet;

use prost::Message;
use prost::bytes::Bytes;
use prost_reflect::{
    DescriptorPool, DynamicMessage, FieldDescriptor, Kind, MessageDescriptor, Value,
};
use tonic::{Code, Status};
use tonic_types::StatusExt;

use super::*;

/// The contract's version, as the folder and the package of the proto name it.
const VERSION: &str = "v1beta1";

fn pool() -> DescriptorPool {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../op_vision_proto/proto");
    let file = format!("op/vision/{VERSION}/vision.proto");
    let set = protox::compile([file], [dir]).unwrap();
    DescriptorPool::from_file_descriptor_set(set).unwrap()
}

fn message(pool: &DescriptorPool, name: &str) -> MessageDescriptor {
    pool.get_message_by_name(&format!("op.vision.{VERSION}.{name}"))
        .unwrap()
}

/// The messages a handler checks: every method's request, and for the stream the two parts that
/// carry data.
fn roots(pool: &DescriptorPool) -> Vec<MessageDescriptor> {
    let service = pool
        .get_service_by_name(&format!("op.vision.{VERSION}.VisionService"))
        .unwrap();
    let mut roots: Vec<MessageDescriptor> = service
        .methods()
        .filter(|method| !method.is_client_streaming())
        .map(|method| method.input())
        .collect();
    roots.push(message(pool, "VideoStart"));
    roots.push(message(pool, "VideoChunk"));
    roots
}

/// A field that can hold more than one value, with the fields that lead to it.
struct Path {
    root: MessageDescriptor,
    fields: Vec<FieldDescriptor>,
    /// The bound is on one element of a repeated string.
    element: bool,
}

impl Path {
    fn key(&self) -> String {
        let leaf = self.fields.last().unwrap();
        let suffix = if self.element { "[]" } else { "" };
        format!("{}.{}{suffix}", leaf.parent_message().name(), leaf.name())
    }

    fn dotted(&self) -> String {
        let names: Vec<&str> = self.fields.iter().map(FieldDescriptor::name).collect();
        names.join(".")
    }
}

fn collect(
    root: &MessageDescriptor,
    at: &MessageDescriptor,
    above: &[FieldDescriptor],
    out: &mut Vec<Path>,
) {
    for field in at.fields() {
        let mut fields = above.to_vec();
        fields.push(field.clone());
        let text = matches!(field.kind(), Kind::String | Kind::Bytes);
        if text || field.is_list() {
            out.push(Path {
                root: root.clone(),
                fields: fields.clone(),
                element: false,
            });
        }
        if field.is_list() && matches!(field.kind(), Kind::String) {
            out.push(Path {
                root: root.clone(),
                fields: fields.clone(),
                element: true,
            });
        }
        if let Kind::Message(child) = field.kind() {
            collect(root, &child, &fields, out);
        }
    }
}

fn paths() -> Vec<Path> {
    let pool = pool();
    let mut out = Vec::new();
    for root in roots(&pool) {
        collect(&root, &root, &[], &mut out);
    }
    out
}

fn value_of(field: &FieldDescriptor, element: bool, size: usize) -> Value {
    let text = |size| Value::String("a".repeat(size));
    if element {
        return Value::List(vec![text(size)]);
    }
    match field.kind() {
        Kind::String if field.is_list() => Value::List(vec![text(1); size]),
        Kind::String => text(size),
        Kind::Bytes => Value::Bytes(Bytes::from(vec![0; size])),
        Kind::Message(child) => Value::List(vec![Value::Message(DynamicMessage::new(child)); size]),
        other => panic!("a repeated field of an unexpected kind: {other:?}"),
    }
}

fn build(at: &MessageDescriptor, fields: &[FieldDescriptor], leaf: Value) -> DynamicMessage {
    let mut message = DynamicMessage::new(at.clone());
    let (first, rest) = fields.split_first().unwrap();
    if rest.is_empty() {
        message.set_field(first, leaf);
    } else {
        let Kind::Message(child) = first.kind() else {
            panic!("{} is not a message", first.name());
        };
        let child = Value::Message(build(&child, rest, leaf));
        message.set_field(
            first,
            if first.is_list() {
                Value::List(vec![child])
            } else {
                child
            },
        );
    }
    message
}

fn check_bytes(name: &str, bytes: &[u8], limits: &Limits) -> Result<(), Status> {
    macro_rules! decode {
        ($($type:ident),*) => {
            match name {
                $(stringify!($type) => check(&$type::decode(bytes).unwrap(), limits),)*
                other => panic!("no decoder for {other}"),
            }
        };
    }
    decode!(
        DetectRequest,
        PoseRequest,
        SegmentRequest,
        OrientedRequest,
        ClassifyRequest,
        PlatesRequest,
        FacesRequest,
        EmbedImageRequest,
        EmbedBoxesRequest,
        SegmentPromptRequest,
        TextRequest,
        EmbedTextRequest,
        ScoreRequest,
        AnalyzeRequest,
        VideoStart,
        VideoChunk
    )
    .map_err(Refusal::status)
}

/// Small live limits, so that the test allocates little.
fn limits() -> Limits {
    Limits {
        max_image_bytes: 64,
        max_chunk_bytes: 32,
        max_text_images: 3,
        max_texts: 4,
        max_score_images: 5,
        max_clip_bytes: 100,
        max_prompt_points: 6,
        ..Limits::default()
    }
}

fn walk_of(limits: &Limits) -> Walk<'_> {
    Walk {
        limits,
        path: String::new(),
        refused: None,
    }
}

#[test]
fn every_request_field_has_a_rule() {
    let fields: BTreeSet<String> = paths().iter().map(Path::key).collect();
    let rules: BTreeSet<String> = RULES.iter().map(|rule| rule.0.to_owned()).collect();
    assert_eq!(rules.len(), RULES.len(), "a key is listed twice");
    assert_eq!(fields, rules);
}

#[test]
fn every_ceiling_is_enforced() {
    let limits = limits();
    let walk = walk_of(&limits);
    for path in paths() {
        let (_, ceiling, reason) = *RULES.iter().find(|rule| rule.0 == path.key()).unwrap();
        let most = walk.ceiling(ceiling);
        let leaf = path.fields.last().unwrap();
        let send = |size| {
            let built = build(&path.root, &path.fields, value_of(leaf, path.element, size));
            check_bytes(path.root.name(), &built.encode_to_vec(), &limits)
        };
        let name = format!("{} {}", path.root.name(), path.dotted());
        send(most).unwrap_or_else(|status| panic!("{name} at the ceiling: {status:?}"));
        let status = send(most + 1).expect_err(&name);
        assert_eq!(status.code(), reason.code(), "{name}");
        let info = status.get_details_error_info().unwrap();
        assert_eq!(info.reason, reason.as_str(), "{name}");
        assert_eq!(
            info.metadata.get("limit"),
            Some(&most.to_string()),
            "{name}"
        );
        let bad = status.get_details_bad_request().unwrap();
        assert_eq!(bad.field_violations[0].field, path.dotted(), "{name}");
    }
}

/// Every time a request can hold.
fn time_paths(
    root: &MessageDescriptor,
    at: &MessageDescriptor,
    above: &[FieldDescriptor],
    out: &mut Vec<Path>,
) {
    for field in at.fields() {
        let Kind::Message(child) = field.kind() else {
            continue;
        };
        let mut fields = above.to_vec();
        fields.push(field);
        if child.full_name() == "google.protobuf.Duration" {
            out.push(Path {
                root: root.clone(),
                fields,
                element: false,
            });
        } else {
            time_paths(root, &child, &fields, out);
        }
    }
}

#[test]
fn no_time_of_a_request_may_be_negative() {
    let pool = pool();
    let mut paths = Vec::new();
    for root in roots(&pool) {
        time_paths(&root, &root, &[], &mut paths);
    }
    let names: Vec<String> = paths.iter().map(Path::dotted).collect();
    assert_eq!(
        names,
        [
            "sampling.every",
            "sampling.start_offset",
            "sampling.end_offset"
        ]
    );
    let limits = limits();
    for path in paths {
        let Some(Kind::Message(kind)) = path.fields.last().map(FieldDescriptor::kind) else {
            panic!("{} is no message", path.dotted());
        };
        let send = |seconds: i64, nanos: i32| {
            let mut time = DynamicMessage::new(kind.clone());
            time.set_field_by_name("seconds", Value::I64(seconds));
            time.set_field_by_name("nanos", Value::I32(nanos));
            let built = build(&path.root, &path.fields, Value::Message(time));
            check_bytes(path.root.name(), &built.encode_to_vec(), &limits)
        };
        let name = path.dotted();
        send(0, 1).unwrap_or_else(|status| panic!("{name}: {status:?}"));
        for (seconds, nanos) in [(0, -1), (-1, 0), (i64::MIN, 0)] {
            let status = send(seconds, nanos).expect_err(&name);
            assert_eq!(status.code(), Code::InvalidArgument, "{name}");
            let bad = status.get_details_bad_request().unwrap();
            assert_eq!(bad.field_violations[0].field, name);
        }
    }
}

#[test]
fn a_video_range_must_end_after_it_starts() {
    let limits = limits();
    let time = |seconds| Some(prost_types::Duration { seconds, nanos: 0 });
    let range = |start, end| VideoStart {
        sampling: Some(Sampling {
            start_offset: start,
            end_offset: end,
            ..Sampling::default()
        }),
        ..VideoStart::default()
    };
    assert!(check(&range(time(2), time(3)), &limits).is_ok());
    assert!(check(&range(time(2), None), &limits).is_ok());
    for (start, end) in [(time(2), time(2)), (time(3), time(2)), (None, time(0))] {
        let status = check(&range(start, end), &limits).unwrap_err().status();
        let bad = status.get_details_bad_request().unwrap();
        assert_eq!(bad.field_violations[0].field, "sampling.end_offset");
    }
}

#[test]
fn a_live_limit_is_never_above_the_contracts() {
    let limits = limits();
    let walk = walk_of(&limits);
    assert_eq!(walk.ceiling(Ceiling::ImageBytes), 64);
    assert_eq!(walk.ceiling(Ceiling::ChunkBytes), 32);
    assert_eq!(walk.ceiling(Ceiling::TextImages), 3);
    assert_eq!(walk.ceiling(Ceiling::Texts), 4);
    assert_eq!(walk.ceiling(Ceiling::ScoreImages), 5);
    assert_eq!(walk.ceiling(Ceiling::PromptPoints), 6);

    let generous = Limits {
        max_chunk_bytes: i32::MAX,
        max_text_images: i32::MAX,
        max_texts: i32::MAX,
        max_score_images: -1,
        max_prompt_points: i32::MAX,
        ..Limits::default()
    };
    let walk = walk_of(&generous);
    assert_eq!(walk.ceiling(Ceiling::ChunkBytes), MAX_CHUNK_BYTES);
    assert_eq!(walk.ceiling(Ceiling::TextImages), MAX_TEXT_IMAGES);
    assert_eq!(walk.ceiling(Ceiling::Texts), MAX_TEXTS);
    assert_eq!(walk.ceiling(Ceiling::ScoreImages), 0);
    assert_eq!(walk.ceiling(Ceiling::PromptPoints), MAX_PROMPT_POINTS);
}

/// One prompt in a request, under the limits an engine states.
fn prompted(prompt: Prompt) -> Result<(), Refusal> {
    let request = SegmentPromptRequest {
        prompts: vec![prompt],
        ..SegmentPromptRequest::default()
    };
    let limits = Limits {
        max_prompt_points: MAX_PROMPT_POINTS as i32,
        ..limits()
    };
    check(&request, &limits)
}

fn at(x: f32, y: f32) -> Point {
    Point { x, y }
}

#[test]
fn a_fifteenth_point_is_refused_and_none_is_dropped() {
    let points = |include, exclude| Prompt {
        include: vec![at(0.5, 0.5); include],
        exclude: vec![at(0.5, 0.5); exclude],
        ..Prompt::default()
    };
    assert!(prompted(points(7, 7)).is_ok());
    assert!(prompted(points(14, 0)).is_ok());
    for (include, exclude, field) in [
        (15, 0, "prompts.include"),
        (8, 7, "prompts.exclude"),
        (1, 14, "prompts.exclude"),
    ] {
        let status = prompted(points(include, exclude)).unwrap_err().status();
        let bad = status.get_details_bad_request().unwrap();
        assert_eq!(bad.field_violations[0].field, field, "{include}+{exclude}");
        let info = status.get_details_error_info().unwrap();
        assert_eq!(info.metadata.get("limit").map(String::as_str), Some("14"));
    }
}

#[test]
fn a_shape_outside_the_picture_or_with_no_area_names_its_field() {
    let include = |point| Prompt {
        include: vec![point],
        ..Prompt::default()
    };
    let exclude = |point| Prompt {
        include: vec![at(0.5, 0.5)],
        exclude: vec![point],
        ..Prompt::default()
    };
    let boxed = |x1, y1, x2, y2| Prompt {
        r#box: Some(Rect { x1, y1, x2, y2 }),
        ..Prompt::default()
    };
    for edge in [at(0.0, 0.0), at(1.0, 1.0)] {
        assert!(prompted(include(edge)).is_ok(), "{edge:?}");
    }
    assert!(prompted(boxed(0.0, 0.0, 1.0, 1.0)).is_ok());
    for (prompt, field) in [
        (include(at(1.2, 0.5)), "prompts.include.x"),
        (include(at(0.5, -0.01)), "prompts.include.y"),
        (include(at(f32::NAN, 0.5)), "prompts.include.x"),
        (exclude(at(0.5, f32::INFINITY)), "prompts.exclude.y"),
        (boxed(0.1, 0.1, 1.5, 0.9), "prompts.box.x2"),
        (boxed(0.1, f32::NEG_INFINITY, 0.9, 0.9), "prompts.box.y1"),
        (boxed(0.5, 0.1, 0.5, 0.9), "prompts.box"),
        (boxed(0.1, 0.9, 0.9, 0.1), "prompts.box"),
    ] {
        let status = prompted(prompt.clone()).expect_err(field).status();
        assert_eq!(status.code(), Code::InvalidArgument, "{field}");
        let bad = status.get_details_bad_request().unwrap();
        assert_eq!(bad.field_violations[0].field, field, "{prompt:?}");
        // a refusal carries the field and never what was in it
        assert_eq!(status.message(), "REQUEST_MALFORMED", "{field}");
    }
}

#[test]
fn a_pointed_object_takes_one_candidate_and_words_take_many() {
    let asked = |include: Vec<Point>, max_candidates| Prompt {
        include,
        max_candidates: Some(max_candidates),
        ..Prompt::default()
    };
    assert!(prompted(asked(Vec::new(), 128)).is_ok());
    assert!(prompted(asked(vec![at(0.5, 0.5)], 1)).is_ok());
    let status = prompted(asked(vec![at(0.5, 0.5)], 2)).unwrap_err().status();
    let bad = status.get_details_bad_request().unwrap();
    assert_eq!(bad.field_violations[0].field, "prompts.max_candidates");
}

fn refused_field(message: &impl Bounded) -> (Code, String) {
    let status = check(message, &limits()).unwrap_err().status();
    let bad = status.get_details_bad_request().unwrap();
    (status.code(), bad.field_violations[0].field.clone())
}

#[test]
fn a_number_outside_its_range_is_refused() {
    for score in [1.5, -0.1, f32::NAN] {
        let request = DetectRequest {
            spec: Some(DetectSpec {
                model: String::new(),
                filter: Some(BoxFilter {
                    score_min: Some(score),
                    ..BoxFilter::default()
                }),
            }),
            ..DetectRequest::default()
        };
        assert_eq!(
            refused_field(&request),
            (Code::InvalidArgument, "spec.filter.score_min".to_owned())
        );
    }
}

#[test]
fn a_clip_above_the_limit_is_refused_by_its_announced_size() {
    let start = |size_bytes| VideoStart {
        source: Some(video_start::Source::Upload(ClipUpload {
            size_bytes,
            sha256: String::new(),
        })),
        ..VideoStart::default()
    };
    assert!(check(&start(100), &limits()).is_ok());
    let status = check(&start(101), &limits()).unwrap_err().status();
    let info = status.get_details_error_info().unwrap();
    assert_eq!(info.reason, "CLIP_TOO_LARGE");
    assert_eq!(refused_field(&start(101)).1, "upload.size_bytes");
}

#[test]
fn the_first_field_at_fault_is_named() {
    let request = DetectRequest {
        client_ref: "a".repeat(MAX_CLIENT_REF_BYTES + 1),
        spec: Some(DetectSpec {
            model: "m".repeat(MAX_NAME_BYTES + 1),
            filter: None,
        }),
        ..DetectRequest::default()
    };
    assert_eq!(refused_field(&request).1, "client_ref");
}
