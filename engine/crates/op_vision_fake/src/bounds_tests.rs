//! The "bounds everywhere" gate. The paths come from the proto's own field list, so a field added
//! to a request message without a ceiling, or a ceiling the walk never applies, fails here.

use std::collections::BTreeSet;
use std::sync::atomic::AtomicU64;

use op_vision_proto::v1beta1::{
    AnalyzeRequest, Box as Rect, ClassifyRequest, DetectRequest, EmbedBoxesRequest,
    EmbedImageRequest, EmbedTextRequest, FacesRequest, OrientedRequest, PlatesRequest, Point,
    PoseRequest, Prompt, Sampling, ScoreRequest, SegmentPromptRequest, SegmentRequest, TextRequest,
    VideoChunk, VideoStart,
};
use prost::Message;
use prost::bytes::Bytes;
use prost_reflect::{
    DescriptorPool, DynamicMessage, FieldDescriptor, Kind, MessageDescriptor, Value,
};
use tonic::Code;
use tonic_types::StatusExt;

use super::{Ceiling, RULES, Walk, check};
use crate::State;

const PACKAGE: &str = "op.vision.v1beta1";

fn pool() -> DescriptorPool {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../op_vision_proto/proto");
    let set = protox::compile(["op/vision/v1beta1/vision.proto"], [dir]).unwrap();
    DescriptorPool::from_file_descriptor_set(set).unwrap()
}

fn message(pool: &DescriptorPool, name: &str) -> MessageDescriptor {
    pool.get_message_by_name(&format!("{PACKAGE}.{name}"))
        .unwrap()
}

/// The messages a handler checks: every method's request, and for the stream the two parts that
/// carry data.
fn roots(pool: &DescriptorPool) -> Vec<MessageDescriptor> {
    let service = pool
        .get_service_by_name(&format!("{PACKAGE}.VisionService"))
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

fn check_bytes(name: &str, bytes: &[u8], state: &State) -> Result<(), tonic::Status> {
    macro_rules! decode {
        ($($type:ident),*) => {
            match name {
                $(stringify!($type) => check(&$type::decode(bytes).unwrap(), state),)*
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
}

/// Small live limits, so that the test allocates little.
fn state() -> State {
    let mut limits = crate::default_limits();
    limits.max_image_bytes = 64;
    limits.max_chunk_bytes = 32;
    limits.max_text_images = 3;
    limits.max_texts = 4;
    limits.max_score_images = 5;
    State {
        limits,
        keys: Vec::new(),
        calls: AtomicU64::new(0),
        #[cfg(feature = "test-support")]
        defect: None,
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
    let state = state();
    let walk = Walk {
        state: &state,
        path: String::new(),
    };
    for path in paths() {
        let (_, ceiling, reason) = *RULES.iter().find(|rule| rule.0 == path.key()).unwrap();
        let most = walk.ceiling(ceiling);
        let leaf = path.fields.last().unwrap();
        let send = |size| {
            let built = build(&path.root, &path.fields, value_of(leaf, path.element, size));
            check_bytes(path.root.name(), &built.encode_to_vec(), &state)
        };
        let name = format!("{} {}", path.root.name(), path.dotted());
        send(most).unwrap_or_else(|status| panic!("{name} at the ceiling: {status:?}"));
        let status = send(most + 1).expect_err(&name);
        assert_eq!(status.code(), reason.code(), "{name}");
        let info = status.get_details_error_info().unwrap();
        assert_eq!(info.reason, reason.as_str(), "{name}");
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
    let state = state();
    for path in paths {
        let Some(Kind::Message(kind)) = path.fields.last().map(FieldDescriptor::kind) else {
            panic!("{} is no message", path.dotted());
        };
        let send = |seconds: i64, nanos: i32| {
            let mut time = DynamicMessage::new(kind.clone());
            time.set_field_by_name("seconds", Value::I64(seconds));
            time.set_field_by_name("nanos", Value::I32(nanos));
            let built = build(&path.root, &path.fields, Value::Message(time));
            check_bytes(path.root.name(), &built.encode_to_vec(), &state)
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
    let state = state();
    let time = |seconds| Some(prost_types::Duration { seconds, nanos: 0 });
    let range = |start, end| VideoStart {
        sampling: Some(Sampling {
            start_offset: start,
            end_offset: end,
            ..Sampling::default()
        }),
        ..VideoStart::default()
    };
    assert!(check(&range(time(2), time(3)), &state).is_ok());
    assert!(check(&range(time(2), None), &state).is_ok());
    for (start, end) in [(time(2), time(2)), (time(3), time(2)), (None, time(0))] {
        let status = check(&range(start, end), &state).unwrap_err();
        let bad = status.get_details_bad_request().unwrap();
        assert_eq!(bad.field_violations[0].field, "sampling.end_offset");
    }
}

#[test]
fn the_live_ceilings_are_read_from_the_limits() {
    let state = state();
    let walk = Walk {
        state: &state,
        path: String::new(),
    };
    assert_eq!(walk.ceiling(Ceiling::ImageBytes), 64);
    assert_eq!(walk.ceiling(Ceiling::ChunkBytes), 32);
    assert_eq!(walk.ceiling(Ceiling::TextImages), 3);
    assert_eq!(walk.ceiling(Ceiling::Texts), 4);
    assert_eq!(walk.ceiling(Ceiling::ScoreImages), 5);
    assert_eq!(walk.ceiling(Ceiling::PromptPoints), 14);
}

#[test]
fn a_shape_the_model_cannot_be_given_is_refused_and_names_its_field() {
    let state = state();
    let at = |x, y| Point { x, y };
    let prompted = |prompt: Prompt| {
        let request = SegmentPromptRequest {
            prompts: vec![prompt],
            ..SegmentPromptRequest::default()
        };
        check(&request, &state)
    };
    let fine = Prompt {
        include: vec![at(1.0, 0.0); 7],
        exclude: vec![at(0.5, 0.5); 7],
        max_candidates: Some(1),
        ..Prompt::default()
    };
    prompted(fine.clone()).unwrap();
    let cases = [
        (
            Prompt {
                include: vec![at(0.5, 0.5); 8],
                ..fine.clone()
            },
            "prompts.exclude",
        ),
        (
            Prompt {
                include: vec![at(f32::NAN, 0.5)],
                ..Prompt::default()
            },
            "prompts.include.x",
        ),
        (
            Prompt {
                exclude: vec![at(0.5, 1.2)],
                ..Prompt::default()
            },
            "prompts.exclude.y",
        ),
        (
            Prompt {
                r#box: Some(Rect {
                    x1: 0.5,
                    y1: 0.1,
                    x2: 0.5,
                    y2: 0.9,
                }),
                ..Prompt::default()
            },
            "prompts.box",
        ),
        (
            Prompt {
                max_candidates: Some(2),
                ..fine
            },
            "prompts.max_candidates",
        ),
    ];
    for (prompt, field) in cases {
        let status = prompted(prompt).expect_err(field);
        let bad = status.get_details_bad_request().unwrap();
        assert_eq!(bad.field_violations[0].field, field);
    }
}

#[test]
fn a_number_outside_its_range_is_refused() {
    let state = state();
    let request = DetectRequest {
        spec: Some(op_vision_proto::v1beta1::DetectSpec {
            model: String::new(),
            filter: Some(op_vision_proto::v1beta1::BoxFilter {
                score_min: Some(1.5),
                ..Default::default()
            }),
        }),
        ..Default::default()
    };
    let status = check(&request, &state).unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument);
    let bad = status.get_details_bad_request().unwrap();
    assert_eq!(bad.field_violations[0].field, "spec.filter.score_min");
}
