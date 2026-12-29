//! The contract's own rules, on the host: the reason and class words, the retry hints, that the
//! proto lists every reason, that every task has a method, that an old reader survives a new field
//! and that a removed field stays gone.

use std::convert::Infallible;
use std::future::{Ready, ready};
use std::str::FromStr;
use std::task::{Context, Poll};

use op_vision_proto::metadata::QueueClass;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::vision_service_client::VisionServiceClient;
use op_vision_proto::v1beta1::{
    AnalyzeRequest, AnalyzeVideoRequest, ClassifyRequest, DetectRequest, DetectSpec,
    EmbedBoxesRequest, EmbedImageRequest, EmbedTextRequest, FacesRequest, OrientedRequest,
    PlatesRequest, PoseRequest, ScoreRequest, SegmentPromptRequest, SegmentRequest, Task,
    TextRequest,
};
use prost::Message;
use prost::encoding::{WireType, encode_key, encode_varint};
use tonic::codegen::{Service, http};

/// A transport that is never called: it only gives the generated client a type.
struct NoTransport;

impl Service<http::Request<tonic::body::Body>> for NoTransport {
    type Response = http::Response<tonic::body::Body>;
    type Error = Infallible;
    type Future = Ready<Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _: http::Request<tonic::body::Body>) -> Self::Future {
        ready(Ok(http::Response::new(tonic::body::Body::empty())))
    }
}

/// Each row does not compile unless the generated client has that method with that request.
macro_rules! method_table {
    ($($task:ident => $method:ident($request:ty)),* $(,)?) => {{
        $(
            let _method = |client: &mut VisionServiceClient<NoTransport>, request: $request| {
                let _call = client.$method(request);
            };
        )*
        vec![$((Task::$task, stringify!($method))),*]
    }};
}

#[test]
fn every_reason_has_one_code_and_fits_the_error_info_rule() {
    for reason in Reason::ALL {
        let word = reason.as_str().as_bytes();
        assert!(word.len() >= 3 && word.len() <= 63, "{reason:?}: length");
        assert!(word[0].is_ascii_uppercase(), "{reason:?}: first byte");
        assert!(
            word.iter()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_'),
            "{reason:?}: characters"
        );
        assert!(word[word.len() - 1] != b'_', "{reason:?}: last byte");
        assert_ne!(reason.code(), tonic::Code::Ok, "{reason:?}");
    }
    let mut words: Vec<&str> = Reason::ALL.into_iter().map(Reason::as_str).collect();
    words.sort_unstable();
    words.dedup();
    assert_eq!(words.len(), Reason::ALL.len(), "a word is used twice");
}

#[test]
fn reason_words_round_trip() {
    for reason in Reason::ALL {
        assert_eq!(Reason::from_str(reason.as_str()), Ok(reason));
    }
    assert!(Reason::from_str("queue_full").is_err());
    assert!(Reason::from_str("NO_SUCH_REASON").is_err());
}

#[test]
fn queue_class_words_are_the_four_of_the_contract() {
    let words: Vec<&str> = QueueClass::ALL
        .into_iter()
        .map(QueueClass::as_str)
        .collect();
    assert_eq!(words, ["live", "interactive", "bulk", "backfill"]);
    for class in QueueClass::ALL {
        assert_eq!(QueueClass::from_str(class.as_str()), Ok(class));
    }
    // The names of today's internal scheduler are not words of the contract.
    assert!(QueueClass::from_str("ingest").is_err());
    assert!(QueueClass::from_str("background").is_err());
    assert!(QueueClass::Live.outranks(QueueClass::Interactive));
    assert!(!QueueClass::Backfill.outranks(QueueClass::Bulk));
    assert!(!QueueClass::Bulk.outranks(QueueClass::Bulk));
}

#[test]
fn the_task_enum_and_the_service_agree() {
    let mut methods = method_table!(
        Detect => detect(DetectRequest),
        Pose => pose(PoseRequest),
        Segment => segment(SegmentRequest),
        Oriented => oriented(OrientedRequest),
        Classify => classify(ClassifyRequest),
        Text => text(TextRequest),
        Plates => plates(PlatesRequest),
        Faces => faces(FacesRequest),
        EmbedImage => embed_image(EmbedImageRequest),
        EmbedBoxes => embed_boxes(EmbedBoxesRequest),
        EmbedText => embed_text(EmbedTextRequest),
        Score => score(ScoreRequest),
        SegmentPrompt => segment_prompt(SegmentPromptRequest),
        Analyze => analyze(AnalyzeRequest),
    );
    // The stream method takes a stream of requests, so it has its own row.
    fn _video(client: &mut VisionServiceClient<NoTransport>) {
        let _call =
            client.analyze_video(tonic::codegen::tokio_stream::empty::<AnalyzeVideoRequest>());
    }
    methods.push((Task::AnalyzeVideo, "analyze_video"));

    let tasks: Vec<Task> = (1..).map_while(|n| Task::try_from(n).ok()).collect();
    assert_eq!(tasks.len(), methods.len(), "a task without a method");
    for task in tasks {
        let name = task
            .as_str_name()
            .strip_prefix("TASK_")
            .unwrap()
            .to_lowercase();
        assert!(
            methods.iter().any(|(t, m)| *t == task && *m == name),
            "{task:?} has no method `{name}`"
        );
    }
}

#[test]
fn a_request_survives_an_unknown_field() {
    let sent = DetectRequest {
        client_ref: "old-reader".to_owned(),
        image: None,
        spec: Some(DetectSpec {
            model: "a-model".to_owned(),
            filter: None,
        }),
    };
    let mut bytes = sent.encode_to_vec();
    encode_key(999, WireType::Varint, &mut bytes);
    encode_varint(7, &mut bytes);
    let got = DetectRequest::decode(bytes.as_slice()).unwrap();
    assert_eq!(got, sent);
}

#[test]
fn hinted_reasons_are_the_ones_of_the_table() {
    let hinted: Vec<&str> = Reason::ALL
        .iter()
        .filter(|r| r.retryable())
        .map(|r| r.as_str())
        .collect();
    assert_eq!(
        hinted,
        [
            "QUEUE_FULL",
            "CLIENT_IN_FLIGHT_LIMIT",
            "MEMORY_BUDGET",
            "ENGINE_NOT_READY",
            "ENGINE_DRAINING",
            "ENGINE_RESTARTING",
            "MODEL_LOADING",
        ]
    );
}

/// A reason as the proto's list gives it: the word, its status code and whether it has a retry time.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Listed {
    word: String,
    code: String,
    retry: bool,
}

/// The reasons the comment of the proto lists. A caller that has only that file reads them there.
fn listed_reasons() -> Option<Vec<Listed>> {
    const PROTO: &str = include_str!("../proto/op/vision/v1beta1/vision.proto");
    let (_, list) = PROTO.split_once("// The reasons, each under its code.")?;
    let (list, _) = list.split_once("// End of the reasons.")?;
    let mut listed = Vec::new();
    let (mut code, mut retry) = (String::new(), false);
    for line in list.lines() {
        if let Some(row) = line.strip_prefix("//     ") {
            let (word, meaning) = row.split_once(": ").unwrap_or((row, ""));
            assert!(!meaning.is_empty(), "no meaning: {line}");
            listed.push(Listed {
                word: word.to_owned(),
                code: code.clone(),
                retry,
            });
        } else if let Some(row) = line.strip_prefix("//   ") {
            let name = row.strip_suffix(" with RetryInfo");
            retry = name.is_some();
            name.unwrap_or(row).clone_into(&mut code);
        }
    }
    listed.sort();
    Some(listed)
}

#[test]
fn the_proto_lists_every_reason_and_no_other() {
    let mut known: Vec<Listed> = Reason::ALL
        .into_iter()
        .map(|reason| Listed {
            word: reason.as_str().to_owned(),
            code: status_word(reason.code()),
            retry: reason.retryable(),
        })
        .collect();
    known.sort();
    assert_eq!(listed_reasons().unwrap(), known);
}

/// A status code as the gRPC guide writes it: `InvalidArgument` is `INVALID_ARGUMENT`.
fn status_word(code: tonic::Code) -> String {
    let mut word = String::new();
    for letter in format!("{code:?}").chars() {
        if letter.is_ascii_uppercase() && !word.is_empty() {
            word.push('_');
        }
        word.push(letter.to_ascii_uppercase());
    }
    word
}

/// The numbers and names of the face mesh cannot come back with another meaning.
#[test]
fn the_mesh_numbers_are_reserved() {
    let proto = concat!(env!("CARGO_MANIFEST_DIR"), "/proto");
    let set = protox::compile(["op/vision/v1beta1/vision.proto"], [proto]).unwrap();
    let messages: Vec<_> = set
        .file
        .iter()
        .filter(|file| file.package() == "op.vision.v1beta1")
        .flat_map(|file| &file.message_type)
        .collect();
    for (name, number, field) in [("FacesSpec", 5, "mesh"), ("Face", 7, "mesh_points")] {
        let message = messages
            .iter()
            .find(|message| message.name() == name)
            .unwrap();
        assert!(
            message
                .reserved_range
                .iter()
                .any(|range| (range.start()..range.end()).contains(&number)),
            "{name}: number {number}"
        );
        assert!(
            message.reserved_name.iter().any(|held| held == field),
            "{name}: name {field}"
        );
    }
    assert!(messages.iter().all(|message| message.name() != "MeshPoint"));
}
