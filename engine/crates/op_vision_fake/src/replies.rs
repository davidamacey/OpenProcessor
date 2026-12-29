//! The reply of every unary method that works from its own request; `analyze` and `capabilities`
//! have their own modules.

use op_vision_proto::v1beta1::{
    ClassifyRequest, ClassifyResponse, DetectRequest, DetectResponse, EmbedBoxesRequest,
    EmbedBoxesResponse, EmbedBoxesResult, EmbedImageRequest, EmbedImageResponse, EmbedTextRequest,
    EmbedTextResponse, FacesRequest, FacesResponse, OrientedRequest, OrientedResponse,
    PlatesRequest, PlatesResponse, PoseRequest, PoseResponse, ScoreRequest, ScoreResponse,
    SegmentPromptRequest, SegmentPromptResponse, SegmentRequest, SegmentResponse, Task, TextPage,
    TextRequest, TextResponse, TextVector,
};
use tonic::Status;

use crate::answers;
use crate::errors::item_status;
use crate::masks::{self, Want};
use crate::models::{IMAGE, image_space, primary};
use crate::source::{Call, Item, only};
use crate::validate::Checked;

/// A request the fake can answer once its images are admitted.
pub(crate) trait Answer: Checked {
    type Reply;

    /// # Errors
    ///
    /// The refusal of the whole call.
    fn answer(&self, call: &Call<'_>, items: &[Item]) -> Result<Self::Reply, Status>;
}

/// Words a fake text tower reads before it cuts a text off.
const MOST_WORDS: usize = 64;

/// The methods on one image with a result of their own.
macro_rules! image_reply {
    ($request:ident => $reply:ident, |$this:ident, $call:ident, $seed:ident| $result:expr) => {
        impl Answer for $request {
            type Reply = $reply;

            fn answer(&self, $call: &Call<'_>, items: &[Item]) -> Result<Self::Reply, Status> {
                let $seed = only(items)?.seed;
                let $this = self;
                Ok($reply {
                    client_ref: $call.echo(&self.client_ref),
                    image: Some(IMAGE),
                    result: Some($result),
                })
            }
        }
    };
}

image_reply!(DetectRequest => DetectResponse, |request, call, seed|
    answers::detect(&seed, request.spec.as_ref(), call.state));
image_reply!(PoseRequest => PoseResponse, |request, call, seed|
    answers::pose(&seed, request.spec.as_ref(), call.state));
image_reply!(SegmentRequest => SegmentResponse, |request, call, seed|
    answers::segment(&seed, request.spec.as_ref()));
image_reply!(OrientedRequest => OrientedResponse, |request, call, seed|
    answers::oriented(&seed, request.spec.as_ref(), call.state));
image_reply!(ClassifyRequest => ClassifyResponse, |request, call, seed| {
    let spec = request.spec.clone().unwrap_or_default();
    let regions = if spec.boxes.is_empty() {
        vec![None]
    } else {
        answers::own_boxes(&spec.boxes).into_iter().map(Some).collect()
    };
    answers::classify(&seed, regions, spec.top_k, call.state)
});
image_reply!(PlatesRequest => PlatesResponse, |request, call, seed| {
    let vehicles = request
        .spec
        .as_ref()
        .filter(|spec| !spec.vehicle_boxes.is_empty())
        .map(|spec| answers::own_boxes(&spec.vehicle_boxes));
    answers::plates(&seed, vehicles, call.state)
});
image_reply!(FacesRequest => FacesResponse, |request, call, seed|
    answers::faces(&seed, request.spec.as_ref(), call.state));
image_reply!(EmbedImageRequest => EmbedImageResponse, |_request, call, seed|
    answers::embed_image(&seed, call.state));
image_reply!(EmbedBoxesRequest => EmbedBoxesResponse, |request, call, seed| {
    let boxes = request.spec.as_ref().map_or_else(Vec::new, |spec| {
        answers::own_boxes(&spec.boxes)
    });
    EmbedBoxesResult {
        space: Some(image_space()),
        vectors: answers::box_vectors(&seed, boxes),
        truncated: false,
    }
});

impl Answer for TextRequest {
    type Reply = TextResponse;

    fn answer(&self, call: &Call<'_>, items: &[Item]) -> Result<Self::Reply, Status> {
        let max_lines = self.spec.as_ref().and_then(|spec| spec.max_lines);
        let pages = items
            .iter()
            .map(|item| TextPage {
                status: Some(item_status(item.err())),
                image: item.ok().map(|_| IMAGE),
                result: item.ok().map(|input| answers::text(&input.seed, max_lines)),
            })
            .collect();
        Ok(TextResponse {
            client_ref: call.echo(&self.client_ref),
            pages,
        })
    }
}

impl Answer for EmbedTextRequest {
    type Reply = EmbedTextResponse;

    fn answer(&self, call: &Call<'_>, _items: &[Item]) -> Result<Self::Reply, Status> {
        let mut vectors: Vec<TextVector> = self
            .texts
            .iter()
            .map(|text| TextVector {
                vector: Some(answers::text_vector(&call.seed_of(text.as_bytes()))),
                truncated: text.split_whitespace().count() > MOST_WORDS,
            })
            .collect();
        if planted!(call.state, BatchOrderReversed) {
            vectors.reverse();
        }
        Ok(EmbedTextResponse {
            client_ref: call.echo(&self.client_ref),
            space: Some(image_space()),
            vectors,
        })
    }
}

impl Answer for ScoreRequest {
    type Reply = ScoreResponse;

    fn answer(&self, call: &Call<'_>, items: &[Item]) -> Result<Self::Reply, Status> {
        let texts: Vec<_> = self
            .texts
            .iter()
            .map(|text| answers::text_vector(&call.seed_of(text.as_bytes())))
            .collect();
        let similarities = items
            .iter()
            .flat_map(|item| {
                let image = item.ok().map(|input| answers::image_vector(&input.seed));
                texts.iter().map(move |text| {
                    image
                        .as_ref()
                        .map_or(0.0, |image| answers::similarity(image, text))
                })
            })
            .collect();
        Ok(ScoreResponse {
            client_ref: call.echo(&self.client_ref),
            space: Some(image_space()),
            image_status: items.iter().map(|item| item_status(item.err())).collect(),
            similarities,
        })
    }
}

impl Answer for SegmentPromptRequest {
    type Reply = SegmentPromptResponse;

    fn answer(&self, call: &Call<'_>, items: &[Item]) -> Result<Self::Reply, Status> {
        let seed = only(items)?.seed;
        Ok(SegmentPromptResponse {
            client_ref: call.echo(&self.client_ref),
            image: Some(IMAGE),
            model: primary(Task::SegmentPrompt),
            results: self
                .prompts
                .iter()
                .map(|prompt| {
                    let want = Want {
                        outlines: self.want_outlines,
                        masks: self.want_masks,
                    };
                    masks::prompted(&seed, prompt, want, call.state)
                })
                .collect::<Result<_, _>>()?,
        })
    }
}
