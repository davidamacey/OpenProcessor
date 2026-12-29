//! The methods of `op.vision.v1beta1.VisionService`. Each does three things of its own: it holds the
//! message to the contract's ceilings, starts the clock, and says in one log line how the call went.
//! The rest is [`super::call`] for a call on one picture, `batch` for a list, `words_calls` for
//! words, `masks` for prompts and `clips` for a video.

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::image_source::Source;
use op_vision_proto::v1beta1::vision_service_server::VisionService;
use op_vision_proto::v1beta1::{
    AnalyzeRequest, AnalyzeResponse, AnalyzeVideoRequest, AnalyzeVideoResponse,
    CapabilitiesRequest, CapabilitiesResponse, ClassifyRequest, ClassifyResponse, DetectRequest,
    DetectResponse, EmbedBoxesRequest, EmbedBoxesResponse, EmbedImageRequest, EmbedImageResponse,
    EmbedTextRequest, EmbedTextResponse, FacesRequest, FacesResponse, ImageSource, OrientedRequest,
    OrientedResponse, PlatesRequest, PlatesResponse, PoseRequest, PoseResponse, ScoreRequest,
    ScoreResponse, SegmentPromptRequest, SegmentPromptResponse, SegmentRequest, SegmentResponse,
    Task, TextRequest, TextResponse,
};
use op_vision_server::bounds::{self, Bounded};
use op_vision_server::clients::Caller;
use op_vision_server::clock;
use op_vision_server::refusal::Refusal;
use tonic::codegen::BoxStream;
use tonic::{Request, Response, Status, Streaming};

use super::call::{self, Call};
use super::capabilities::{self, built};
use super::clips::{self, Desk};
use super::masks::{self, MaskDesk};
use super::{Vision, batch, words_calls};
use crate::front::{State, door};
use crate::pipeline::{Pipeline, RequestState};

/// The task layer over the front's own state: one pipeline, one cap, one drain.
pub(in crate::front) struct VisionFront<P> {
    state: Arc<State<P>>,
    vision: Arc<Vision>,
    /// What takes the clips; `None` where they are off.
    desk: Option<Arc<Desk>>,
    /// What makes the masks; `None` where this engine has no segmenter.
    masks: Option<Arc<MaskDesk>>,
}

/// A method on one picture with one spec: an `Analyze` of one task.
trait OneTask: Bounded {
    const TASK: Task;
    type Response;
    fn image_bytes(&self) -> u64;
    fn analyze(self) -> AnalyzeRequest;
    fn response(answer: AnalyzeResponse) -> Self::Response;
}

macro_rules! one_task {
    ($task:ident, $request:ident, $response:ident, $field:ident) => {
        impl OneTask for $request {
            const TASK: Task = Task::$task;
            type Response = $response;

            fn image_bytes(&self) -> u64 {
                picture_bytes(self.image.as_ref())
            }

            fn analyze(self) -> AnalyzeRequest {
                AnalyzeRequest {
                    client_ref: self.client_ref,
                    image: self.image,
                    $field: Some(self.spec.unwrap_or_default()),
                    ..AnalyzeRequest::default()
                }
            }

            fn response(answer: AnalyzeResponse) -> $response {
                $response {
                    client_ref: answer.client_ref,
                    image: answer.image,
                    result: answer.$field,
                }
            }
        }
    };
}
one_task!(Detect, DetectRequest, DetectResponse, detect);
one_task!(Pose, PoseRequest, PoseResponse, pose);
one_task!(Segment, SegmentRequest, SegmentResponse, segment);
one_task!(Oriented, OrientedRequest, OrientedResponse, oriented);
one_task!(Classify, ClassifyRequest, ClassifyResponse, classify);
one_task!(Plates, PlatesRequest, PlatesResponse, plates);
one_task!(Faces, FacesRequest, FacesResponse, faces);
one_task!(
    EmbedImage,
    EmbedImageRequest,
    EmbedImageResponse,
    embed_image
);
one_task!(
    EmbedBoxes,
    EmbedBoxesRequest,
    EmbedBoxesResponse,
    embed_boxes
);

/// The refusal of a method this engine has not built.
fn not_built() -> Refusal {
    Refusal::new(Reason::TaskNotBuilt)
}

/// The bytes a call's picture has, as the message states them.
fn picture_bytes(image: Option<&ImageSource>) -> u64 {
    match image.and_then(|image| image.source.as_ref()) {
        Some(Source::Content(bytes)) => bytes.len() as u64,
        Some(Source::Key(key)) => u64::try_from(key.size_bytes).unwrap_or(0),
        None => 0,
    }
}

/// The bytes the pictures of a list have.
fn all_bytes(images: &[ImageSource]) -> u64 {
    images.iter().map(|image| picture_bytes(Some(image))).sum()
}

/// A call that passed its bounds, as a method hands it on.
struct Admitted {
    caller: Caller,
    arrived: Instant,
    /// How long the engine works on it, from its arrival.
    budget: Duration,
}

impl<P: Pipeline> VisionFront<P> {
    pub(in crate::front) fn new(
        state: Arc<State<P>>,
        vision: Arc<Vision>,
        desk: Option<Arc<Desk>>,
        masks: Option<Arc<MaskDesk>>,
    ) -> Self {
        Self {
            state,
            vision,
            desk,
            masks,
        }
    }

    /// The largest message of the task layer, bytes.
    pub(in crate::front) fn max_message(&self) -> usize {
        usize::try_from(self.vision.limits.max_message_bytes).unwrap_or(usize::MAX)
    }

    /// Every method that runs: the sign-in, the clock, the bounds of the message, then `work`. The
    /// log line names the client, the method and how it ended, never what was asked about or found;
    /// `image_bytes` says how large the pictures of the message are.
    async fn method<R: Bounded, T, F: Future<Output = Result<T, Refusal>>>(
        &self,
        request: Request<R>,
        task: Task,
        image_bytes: impl FnOnce(&R) -> u64,
        work: impl FnOnce(Admitted, R) -> F,
    ) -> Result<T, Status> {
        let arrived = Instant::now();
        let caller = door::caller(request.extensions())?.clone();
        let budget = clock::budget(request.metadata().as_ref(), &self.vision.limits);
        let message = request.into_inner();
        let (client, class) = (caller.name().to_owned(), caller.class().as_str());
        let mut bytes = 0;
        let answered = if built(task) {
            match bounds::check(&message, &self.vision.limits) {
                Ok(()) => {
                    bytes = image_bytes(&message);
                    let admitted = Admitted {
                        caller,
                        arrived,
                        budget,
                    };
                    work(admitted, message).await
                }
                Err(refusal) => Err(refusal),
            }
        } else {
            Err(not_built())
        };
        let ended = answered
            .as_ref()
            .map_or_else(|e| e.reason().as_str(), |_| "OK");
        tracing::info!(
            client,
            class,
            method = task.as_str_name(),
            ended,
            ms = arrived.elapsed().as_millis() as u64,
            image_bytes = bytes,
            "vision call"
        );
        answered.map_err(Refusal::status)
    }

    /// One call on one picture: `task` alone, or an `Analyze` of what the message asks.
    async fn on_one_picture<R: Bounded>(
        &self,
        request: Request<R>,
        task: Task,
        image_bytes: impl FnOnce(&R) -> u64,
        analyze: impl FnOnce(R) -> AnalyzeRequest,
    ) -> Result<AnalyzeResponse, Status> {
        let work = |admitted: Admitted, message: R| {
            let call = Call {
                caller: admitted.caller,
                arrived: admitted.arrived,
                budget: admitted.budget,
                one: (task != Task::Analyze).then_some(task),
                request: analyze(message),
            };
            call::answer(&self.state, &self.vision, call)
        };
        self.method(request, task, image_bytes, work).await
    }

    async fn one<R: OneTask>(&self, request: Request<R>) -> Result<Response<R::Response>, Status> {
        let answer = self
            .on_one_picture(request, R::TASK, R::image_bytes, R::analyze)
            .await?;
        Ok(Response::new(R::response(answer)))
    }

    /// `work` for the caller of an admitted call, under its clock and its turn.
    async fn timed<T, F: Future<Output = Result<T, Refusal>>>(
        &self,
        admitted: Admitted,
        work: impl FnOnce(Caller, Arc<RequestState>) -> F,
    ) -> Result<T, Refusal> {
        let Admitted {
            caller,
            arrived,
            budget,
        } = admitted;
        let turn = door::turn_of(&caller);
        let work = |shared| work(caller, shared);
        call::timed(&self.state, arrived, budget, turn, work).await
    }
}

#[tonic::async_trait]
impl<P: Pipeline> VisionService for VisionFront<P> {
    async fn capabilities(
        &self,
        request: Request<CapabilitiesRequest>,
    ) -> Result<Response<CapabilitiesResponse>, Status> {
        let caller = door::caller(request.extensions())?;
        let masks = self.masks.as_deref().map(MaskDesk::state);
        let clips = self.desk.is_some();
        let answer = capabilities::of(&self.state, &self.vision, clips, masks, caller).await;
        Ok(Response::new(answer))
    }

    async fn detect(
        &self,
        request: Request<DetectRequest>,
    ) -> Result<Response<DetectResponse>, Status> {
        self.one(request).await
    }

    async fn pose(&self, request: Request<PoseRequest>) -> Result<Response<PoseResponse>, Status> {
        self.one(request).await
    }

    async fn segment(
        &self,
        request: Request<SegmentRequest>,
    ) -> Result<Response<SegmentResponse>, Status> {
        self.one(request).await
    }

    async fn oriented(
        &self,
        request: Request<OrientedRequest>,
    ) -> Result<Response<OrientedResponse>, Status> {
        self.one(request).await
    }

    async fn classify(
        &self,
        request: Request<ClassifyRequest>,
    ) -> Result<Response<ClassifyResponse>, Status> {
        self.one(request).await
    }

    async fn plates(
        &self,
        request: Request<PlatesRequest>,
    ) -> Result<Response<PlatesResponse>, Status> {
        self.one(request).await
    }

    async fn faces(
        &self,
        request: Request<FacesRequest>,
    ) -> Result<Response<FacesResponse>, Status> {
        self.one(request).await
    }

    async fn embed_image(
        &self,
        request: Request<EmbedImageRequest>,
    ) -> Result<Response<EmbedImageResponse>, Status> {
        self.one(request).await
    }

    async fn embed_boxes(
        &self,
        request: Request<EmbedBoxesRequest>,
    ) -> Result<Response<EmbedBoxesResponse>, Status> {
        self.one(request).await
    }

    async fn analyze(
        &self,
        request: Request<AnalyzeRequest>,
    ) -> Result<Response<AnalyzeResponse>, Status> {
        let bytes = |message: &AnalyzeRequest| picture_bytes(message.image.as_ref());
        let answer = self
            .on_one_picture(request, Task::Analyze, bytes, |message| message)
            .await?;
        Ok(Response::new(answer))
    }

    async fn segment_prompt(
        &self,
        request: Request<SegmentPromptRequest>,
    ) -> Result<Response<SegmentPromptResponse>, Status> {
        let bytes = |message: &SegmentPromptRequest| picture_bytes(message.image.as_ref());
        let work = |admitted, message| {
            self.timed(admitted, |caller, shared| {
                let engine = (&*self.state, &*self.vision);
                let desk = self.masks.as_deref();
                masks::segment_prompt(engine, desk, caller, message, shared)
            })
        };
        let task = Task::SegmentPrompt;
        let answer = Box::pin(self.method(request, task, bytes, work)).await?;
        Ok(Response::new(answer))
    }

    async fn text(&self, request: Request<TextRequest>) -> Result<Response<TextResponse>, Status> {
        let bytes = |message: &TextRequest| all_bytes(&message.images);
        let work = |admitted, message| {
            self.timed(admitted, |caller, shared| {
                batch::text(&self.state, &self.vision, caller, message, shared)
            })
        };
        let answer = self.method(request, Task::Text, bytes, work).await?;
        Ok(Response::new(answer))
    }

    async fn embed_text(
        &self,
        request: Request<EmbedTextRequest>,
    ) -> Result<Response<EmbedTextResponse>, Status> {
        let work = |admitted, message| {
            self.timed(admitted, |_, shared| {
                words_calls::embed_text(&self.state, &self.vision, message, shared)
            })
        };
        let answer = self.method(request, Task::EmbedText, |_| 0, work).await?;
        Ok(Response::new(answer))
    }

    async fn score(
        &self,
        request: Request<ScoreRequest>,
    ) -> Result<Response<ScoreResponse>, Status> {
        let bytes = |message: &ScoreRequest| all_bytes(&message.images);
        let work = |admitted, message| {
            self.timed(admitted, |caller, shared| {
                words_calls::score(&self.state, &self.vision, caller, message, shared)
            })
        };
        let answer = self.method(request, Task::Score, bytes, work).await?;
        Ok(Response::new(answer))
    }

    type AnalyzeVideoStream = BoxStream<AnalyzeVideoResponse>;

    async fn analyze_video(
        &self,
        request: Request<Streaming<AnalyzeVideoRequest>>,
    ) -> Result<Response<Self::AnalyzeVideoStream>, Status> {
        clips::analyze_video(&self.state, &self.vision, self.desk.as_ref(), request).await
    }
}
