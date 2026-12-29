//! The fourteen unary methods that take work, as one request type and one answer type, so that a
//! check is written once and runs on all of them.
//!
//! The message named `Box` is imported as `Rect`: the standard `Box` stays the standard one.

use std::time::Duration;

use op_vision_proto::v1beta1::image_source::Source;
use op_vision_proto::v1beta1::vision_service_client::VisionServiceClient;
use op_vision_proto::v1beta1::{
    AnalyzeRequest, AnalyzeResponse, Box as Rect, ClassifyRequest, ClassifyResponse, ClassifySpec,
    DetectRequest, DetectResponse, DetectSpec, EmbedBoxesRequest, EmbedBoxesResponse,
    EmbedBoxesSpec, EmbedImageRequest, EmbedImageResponse, EmbedImageSpec, EmbedTextRequest,
    EmbedTextResponse, FacesRequest, FacesResponse, FacesSpec, ImageSource, OrientedRequest,
    OrientedResponse, OrientedSpec, PlatesRequest, PlatesResponse, PlatesSpec, PoseRequest,
    PoseResponse, PoseSpec, Prompt, ScoreRequest, ScoreResponse, SegmentPromptRequest,
    SegmentPromptResponse, SegmentRequest, SegmentResponse, SegmentSpec, Task, TextRequest,
    TextResponse, TextSpec,
};
use prost::Message;
use prost_reflect::{DescriptorPool, DynamicMessage};
use tonic::metadata::MetadataMap;
use tonic::transport::Channel;
use tonic::{Request, Status};

pub(crate) const PACKAGE: &str = "op.vision.v1beta1";

/// The client every call is made with.
pub(crate) type Client = VisionServiceClient<Channel>;

macro_rules! wire_methods {
    ($($task:ident / $method:ident: $request:ident => $response:ident,)*) => {
        /// The request of one unary method.
        #[derive(Clone)]
        pub(crate) enum Call {
            $($task(Box<$request>),)*
        }

        /// Its answer.
        pub(crate) enum Answer {
            $($task(Box<$response>),)*
        }

        /// The tasks of the unary methods that take work.
        pub(crate) const UNARY: &[Task] = &[$(Task::$task,)*];

        impl Call {
            pub(crate) fn name(&self) -> &'static str {
                match self {
                    $(Self::$task(_) => stringify!($task),)*
                }
            }

            pub(crate) fn client_ref_mut(&mut self) -> &mut String {
                match self {
                    $(Self::$task(message) => &mut message.client_ref,)*
                }
            }

            pub(crate) async fn send(
                self,
                client: &mut Client,
                metadata: MetadataMap,
                deadline: Duration,
            ) -> Result<Answer, Status> {
                match self {
                    $(Self::$task(message) => {
                        let mut request = Request::new(*message);
                        *request.metadata_mut() = metadata;
                        request.set_timeout(deadline);
                        client
                            .$method(request)
                            .await
                            .map(|response| Answer::$task(Box::new(response.into_inner())))
                    })*
                }
            }
        }

        impl Answer {
            pub(crate) fn client_ref(&self) -> &str {
                match self {
                    $(Self::$task(message) => &message.client_ref,)*
                }
            }

            /// The answer as its descriptor sees it.
            pub(crate) fn dynamic(&self, pool: &DescriptorPool) -> Option<DynamicMessage> {
                match self {
                    $(Self::$task(message) => {
                        reflect(pool, stringify!($response), message)
                    })*
                }
            }
        }
    };
}

wire_methods!(
    Detect / detect: DetectRequest => DetectResponse,
    Pose / pose: PoseRequest => PoseResponse,
    Segment / segment: SegmentRequest => SegmentResponse,
    Oriented / oriented: OrientedRequest => OrientedResponse,
    Classify / classify: ClassifyRequest => ClassifyResponse,
    Text / text: TextRequest => TextResponse,
    Plates / plates: PlatesRequest => PlatesResponse,
    Faces / faces: FacesRequest => FacesResponse,
    EmbedImage / embed_image: EmbedImageRequest => EmbedImageResponse,
    EmbedBoxes / embed_boxes: EmbedBoxesRequest => EmbedBoxesResponse,
    EmbedText / embed_text: EmbedTextRequest => EmbedTextResponse,
    Score / score: ScoreRequest => ScoreResponse,
    SegmentPrompt / segment_prompt: SegmentPromptRequest => SegmentPromptResponse,
    Analyze / analyze: AnalyzeRequest => AnalyzeResponse,
);

/// Any message of the contract as its descriptor sees it.
pub(crate) fn reflect(
    pool: &DescriptorPool,
    name: &str,
    message: &impl Message,
) -> Option<DynamicMessage> {
    let descriptor = pool.get_message_by_name(&format!("{PACKAGE}.{name}"))?;
    DynamicMessage::decode(descriptor, message.encode_to_vec().as_slice()).ok()
}

impl Call {
    /// Puts `source` wherever the call takes an image. False for a call that takes none.
    pub(crate) fn set_image(&mut self, source: ImageSource) -> bool {
        let image = match self {
            Self::Detect(m) => &mut m.image,
            Self::Pose(m) => &mut m.image,
            Self::Segment(m) => &mut m.image,
            Self::Oriented(m) => &mut m.image,
            Self::Classify(m) => &mut m.image,
            Self::Plates(m) => &mut m.image,
            Self::Faces(m) => &mut m.image,
            Self::EmbedImage(m) => &mut m.image,
            Self::EmbedBoxes(m) => &mut m.image,
            Self::SegmentPrompt(m) => &mut m.image,
            Self::Analyze(m) => &mut m.image,
            Self::Text(m) => {
                m.images = vec![source];
                return true;
            }
            Self::Score(m) => {
                m.images = vec![source];
                return true;
            }
            Self::EmbedText(_) => return false,
        };
        *image = Some(source);
        true
    }
}

pub(crate) fn content(bytes: &[u8]) -> ImageSource {
    ImageSource {
        source: Some(Source::Content(bytes.to_vec().into())),
    }
}

/// The boxes the calls that take boxes are given.
pub(crate) fn boxes() -> Vec<Rect> {
    [
        (0.1, 0.1, 0.6, 0.6),
        (0.3, 0.2, 0.9, 0.8),
        (0.0, 0.5, 0.4, 1.0),
    ]
    .into_iter()
    .map(|(x1, y1, x2, y2)| Rect { x1, y1, x2, y2 })
    .collect()
}

pub(crate) fn faces_spec() -> FacesSpec {
    FacesSpec {
        identity_vectors: true,
        expressions: true,
        ..FacesSpec::default()
    }
}

pub(crate) fn texts() -> Vec<String> {
    vec!["a red car".to_owned(), "a dog".to_owned()]
}

/// A valid request of the method of `task` over `image`; `None` for a task with no unary method
/// that takes work.
pub(crate) fn sample(task: Task, image: &[u8], served: impl Fn(Task) -> bool) -> Option<Call> {
    let source = Some(content(image));
    let prompts = vec![
        Prompt {
            text: "a wheel".to_owned(),
            ..Prompt::default()
        },
        Prompt {
            text: "a window".to_owned(),
            ..Prompt::default()
        },
    ];
    Some(match task {
        Task::Detect => Call::Detect(Box::new(DetectRequest {
            image: source,
            ..DetectRequest::default()
        })),
        Task::Pose => Call::Pose(Box::new(PoseRequest {
            image: source,
            ..PoseRequest::default()
        })),
        Task::Segment => Call::Segment(Box::new(SegmentRequest {
            image: source,
            ..SegmentRequest::default()
        })),
        Task::Oriented => Call::Oriented(Box::new(OrientedRequest {
            image: source,
            ..OrientedRequest::default()
        })),
        Task::Classify => Call::Classify(Box::new(ClassifyRequest {
            image: source,
            spec: Some(ClassifySpec {
                boxes: boxes(),
                top_k: 2,
                ..ClassifySpec::default()
            }),
            ..ClassifyRequest::default()
        })),
        Task::Text => Call::Text(Box::new(TextRequest {
            images: vec![content(image)],
            ..TextRequest::default()
        })),
        Task::Plates => Call::Plates(Box::new(PlatesRequest {
            image: source,
            ..PlatesRequest::default()
        })),
        Task::Faces => Call::Faces(Box::new(FacesRequest {
            image: source,
            spec: Some(faces_spec()),
            ..FacesRequest::default()
        })),
        Task::EmbedImage => Call::EmbedImage(Box::new(EmbedImageRequest {
            image: source,
            ..EmbedImageRequest::default()
        })),
        Task::EmbedBoxes => Call::EmbedBoxes(Box::new(EmbedBoxesRequest {
            image: source,
            spec: Some(EmbedBoxesSpec {
                boxes: boxes(),
                ..EmbedBoxesSpec::default()
            }),
            ..EmbedBoxesRequest::default()
        })),
        Task::EmbedText => Call::EmbedText(Box::new(EmbedTextRequest {
            texts: texts(),
            ..EmbedTextRequest::default()
        })),
        Task::Score => Call::Score(Box::new(ScoreRequest {
            images: vec![content(image)],
            texts: texts(),
            ..ScoreRequest::default()
        })),
        Task::SegmentPrompt => Call::SegmentPrompt(Box::new(SegmentPromptRequest {
            image: source,
            prompts,
            want_outlines: true,
            want_masks: true,
            ..SegmentPromptRequest::default()
        })),
        Task::Analyze => Call::Analyze(Box::new(every_task(image, served))),
        Task::AnalyzeVideo | Task::Unspecified => return None,
    })
}

/// An `Analyze` of every served task. Crops come from the rows of `detect` or `pose`, so they are asked
/// only with one of them.
pub(crate) fn every_task(image: &[u8], served: impl Fn(Task) -> bool) -> AnalyzeRequest {
    let rows = served(Task::Detect) || served(Task::Pose);
    analyze(image, |task| {
        served(task) && (rows || !matches!(task, Task::Classify | Task::EmbedBoxes))
    })
}

/// An `Analyze` that asks for every task `wanted` says yes to.
pub(crate) fn analyze(image: &[u8], wanted: impl Fn(Task) -> bool) -> AnalyzeRequest {
    AnalyzeRequest {
        image: Some(content(image)),
        detect: wanted(Task::Detect).then(DetectSpec::default),
        pose: wanted(Task::Pose).then(PoseSpec::default),
        segment: wanted(Task::Segment).then(SegmentSpec::default),
        oriented: wanted(Task::Oriented).then(OrientedSpec::default),
        classify: wanted(Task::Classify).then(ClassifySpec::default),
        text: wanted(Task::Text).then(TextSpec::default),
        plates: wanted(Task::Plates).then(PlatesSpec::default),
        faces: wanted(Task::Faces).then(faces_spec),
        embed_image: wanted(Task::EmbedImage).then(EmbedImageSpec::default),
        embed_boxes: wanted(Task::EmbedBoxes).then(EmbedBoxesSpec::default),
        ..AnalyzeRequest::default()
    }
}
