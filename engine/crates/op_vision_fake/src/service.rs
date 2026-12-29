//! The gRPC service. Every unary method that takes work goes through one path: the caller, its
//! place in flight, what the request may hold, what it names, its images, the answer, all within
//! the call's time.
//!
//! The message named `Box` is never imported here: `#[tonic::async_trait]` expands to the standard
//! `Box`.

use std::sync::Arc;

use op_vision_proto::v1beta1::vision_service_server::VisionService;
use op_vision_proto::v1beta1::{
    AnalyzeRequest, AnalyzeResponse, AnalyzeVideoRequest, AnalyzeVideoResponse,
    CapabilitiesRequest, CapabilitiesResponse, ClassifyRequest, ClassifyResponse, DetectRequest,
    DetectResponse, EmbedBoxesRequest, EmbedBoxesResponse, EmbedImageRequest, EmbedImageResponse,
    EmbedTextRequest, EmbedTextResponse, FacesRequest, FacesResponse, OrientedRequest,
    OrientedResponse, PlatesRequest, PlatesResponse, PoseRequest, PoseResponse, ScoreRequest,
    ScoreResponse, SegmentPromptRequest, SegmentPromptResponse, SegmentRequest, SegmentResponse,
    TextRequest, TextResponse,
};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming};

use crate::replies::Answer;
use crate::source::Call;
use crate::{State, auth, bounds, capabilities, clock, errors, video};

pub(crate) struct Fake {
    pub(crate) state: Arc<State>,
}

impl Fake {
    async fn unary<R: Answer + Send + Sync>(
        &self,
        request: Request<R>,
    ) -> Result<Response<R::Reply>, Status>
    where
        R::Reply: Send,
    {
        let state = &*self.state;
        let client = auth::caller_of(&request)?;
        let _slot = auth::take_slot(state, &client)?;
        let budget = clock::budget(request.metadata(), &state.limits);
        let message = request.get_ref();
        bounds::check(message, state)?;
        message.check(state)?;
        let call = Call::new(state, &client);
        let (items, hold) = call.admit(message.images())?;
        let work = async {
            tokio::time::sleep(hold).await;
            message.answer(&call, &items)
        };
        let reply = if planted!(state, DeadlineNotKept) {
            work.await
        } else {
            tokio::time::timeout(budget, work)
                .await
                .unwrap_or_else(|_| Err(errors::out_of_time()))
        };
        reply.map(Response::new)
    }
}

#[tonic::async_trait]
impl VisionService for Fake {
    async fn capabilities(
        &self,
        request: Request<CapabilitiesRequest>,
    ) -> Result<Response<CapabilitiesResponse>, Status> {
        let client = auth::caller_of(&request)?;
        Ok(Response::new(capabilities::answer(&self.state, &client)))
    }

    async fn detect(
        &self,
        request: Request<DetectRequest>,
    ) -> Result<Response<DetectResponse>, Status> {
        self.unary(request).await
    }

    async fn pose(&self, request: Request<PoseRequest>) -> Result<Response<PoseResponse>, Status> {
        self.unary(request).await
    }

    async fn segment(
        &self,
        request: Request<SegmentRequest>,
    ) -> Result<Response<SegmentResponse>, Status> {
        self.unary(request).await
    }

    async fn oriented(
        &self,
        request: Request<OrientedRequest>,
    ) -> Result<Response<OrientedResponse>, Status> {
        self.unary(request).await
    }

    async fn classify(
        &self,
        request: Request<ClassifyRequest>,
    ) -> Result<Response<ClassifyResponse>, Status> {
        self.unary(request).await
    }

    async fn plates(
        &self,
        request: Request<PlatesRequest>,
    ) -> Result<Response<PlatesResponse>, Status> {
        self.unary(request).await
    }

    async fn faces(
        &self,
        request: Request<FacesRequest>,
    ) -> Result<Response<FacesResponse>, Status> {
        self.unary(request).await
    }

    async fn embed_image(
        &self,
        request: Request<EmbedImageRequest>,
    ) -> Result<Response<EmbedImageResponse>, Status> {
        self.unary(request).await
    }

    async fn embed_boxes(
        &self,
        request: Request<EmbedBoxesRequest>,
    ) -> Result<Response<EmbedBoxesResponse>, Status> {
        self.unary(request).await
    }

    async fn segment_prompt(
        &self,
        request: Request<SegmentPromptRequest>,
    ) -> Result<Response<SegmentPromptResponse>, Status> {
        self.unary(request).await
    }

    async fn text(&self, request: Request<TextRequest>) -> Result<Response<TextResponse>, Status> {
        self.unary(request).await
    }

    async fn embed_text(
        &self,
        request: Request<EmbedTextRequest>,
    ) -> Result<Response<EmbedTextResponse>, Status> {
        self.unary(request).await
    }

    async fn score(
        &self,
        request: Request<ScoreRequest>,
    ) -> Result<Response<ScoreResponse>, Status> {
        self.unary(request).await
    }

    async fn analyze(
        &self,
        request: Request<AnalyzeRequest>,
    ) -> Result<Response<AnalyzeResponse>, Status> {
        self.unary(request).await
    }

    type AnalyzeVideoStream = ReceiverStream<Result<AnalyzeVideoResponse, Status>>;

    async fn analyze_video(
        &self,
        request: Request<Streaming<AnalyzeVideoRequest>>,
    ) -> Result<Response<Self::AnalyzeVideoStream>, Status> {
        video::analyze_video(&self.state, request).await
    }
}
