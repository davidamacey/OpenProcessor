//! The card's engine behind the door, and layer 1 of it: `ModelInfer` with the product's own plan,
//! which is what the product's routes send (`contracts/json/vision_spaces.json`, `defaults`).

pub mod clips;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use frame_engine::engine::GpuPipeline;
use frame_engine::front::Front;
use frame_engine::front::vision::Vision;
use frame_engine::metrics::Metrics;
use frame_engine::pipeline::Pipeline;
use frame_engine::proto::ModelInferRequest;
use frame_engine::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use frame_engine::proto::model_infer_request::InferInputTensor;
use frame_engine::repository::ModelRepository;
use frame_engine::settings::Settings;
use frame_engine::wire::bytes_tensor::{pack, unpack};
use op_vision_proto::v1beta1::ImageSource;
use op_vision_proto::v1beta1::image_source::Source;
use op_vision_proto::v1beta1::vision_service_client::VisionServiceClient;
use serde_json::{Value, json};
use tonic::Request;
use tonic::transport::Channel;

use crate::door_host::{Files, Host, PATIENT, PRODUCT, signed};

/// The values the product runs with where a deployment sets nothing.
pub const SPACES: &str = include_str!("../../../../../contracts/json/vision_spaces.json");
/// How long one call may take: a first call runs a model's first batch.
const CALL: Duration = Duration::from_secs(50);
const MESSAGE_BYTES: usize = 16 << 20;

/// The repository root: the fixtures and the tracked OCR dictionary are read from it.
pub fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// `defaults.<name>` of the product's values: the spec of one branch as the product sends it.
pub fn default_of(name: &str) -> Value {
    let all: Value = serde_json::from_str(SPACES).expect("vision_spaces.json");
    let spec = all["defaults"][name].clone();
    assert!(!spec.is_null(), "vision_spaces.json has no defaults.{name}");
    spec
}

/// The image space of `name`.
pub fn space_of(name: &str) -> Value {
    let all: Value = serde_json::from_str(SPACES).expect("vision_spaces.json");
    all["image_spaces"]
        .as_array()
        .and_then(|spaces| spaces.iter().find(|space| space["space"] == name))
        .unwrap_or_else(|| panic!("vision_spaces.json has no space {name}"))
        .clone()
}

/// The embed specs of the default whole-picture and box spaces.
pub fn embed_specs() -> (Value, Value) {
    let all: Value = serde_json::from_str(SPACES).expect("vision_spaces.json");
    let frame = space_of(all["default_frame_space"].as_str().expect("a space"));
    let crop = space_of(all["default_crop_space"].as_str().expect("a space"));
    (
        json!({
            "model": frame["image_model"],
            "size": frame["frame"]["input_size"],
            "frame_recipe": frame["frame"]["recipe"],
        }),
        json!({
            "model": crop["image_model"],
            "size": crop["crop"]["input_size"],
            "batch": default_of("crop_batch"),
            "crop_recipe": crop["crop"]["recipe"],
            "fill": crop["crop"]["fill"],
        }),
    )
}

/// One output of a `ModelInfer` answer.
struct Output {
    datatype: String,
    shape: Vec<i64>,
    bytes: Bytes,
}

/// The outputs of one `ModelInfer` answer by name.
pub struct Outputs(HashMap<String, Output>);

impl Outputs {
    fn get(&self, name: &str, datatype: &str) -> &Output {
        let output = self
            .0
            .get(name)
            .unwrap_or_else(|| panic!("layer 1 answered no {name}"));
        assert_eq!(output.datatype, datatype, "{name}");
        output
    }

    /// The rows of `name`: its first dimension.
    pub fn rows(&self, name: &str) -> usize {
        let output = self
            .0
            .get(name)
            .unwrap_or_else(|| panic!("layer 1 answered no {name}"));
        usize::try_from(output.shape[0]).expect("a row count")
    }

    pub fn f32s(&self, name: &str) -> Vec<f32> {
        let bytes = &self.get(name, "FP32").bytes;
        let values = bytes.as_chunks::<4>().0.iter();
        values.map(|v| f32::from_le_bytes(*v)).collect()
    }

    pub fn f64s(&self, name: &str) -> Vec<f64> {
        let bytes = &self.get(name, "FP64").bytes;
        let values = bytes.as_chunks::<8>().0.iter();
        values.map(|v| f64::from_le_bytes(*v)).collect()
    }

    pub fn i32s(&self, name: &str) -> Vec<i32> {
        let bytes = &self.get(name, "INT32").bytes;
        let values = bytes.as_chunks::<4>().0.iter();
        values.map(|v| i32::from_le_bytes(*v)).collect()
    }

    pub fn bools(&self, name: &str) -> Vec<bool> {
        self.get(name, "BOOL")
            .bytes
            .iter()
            .map(|&v| v != 0)
            .collect()
    }

    pub fn texts(&self, name: &str) -> Vec<String> {
        unpack(&self.get(name, "BYTES").bytes)
            .expect("packed texts")
            .iter()
            .map(|text| String::from_utf8_lossy(text).into_owned())
            .collect()
    }
}

/// A tensor of a `ModelInfer` call: name, datatype, shape, little-endian values.
pub type Input = (&'static str, &'static str, Vec<i64>, Bytes);

/// The engine on the card with its two layers served behind the door.
pub struct Card {
    host: Host,
    channel: Channel,
    pipeline: Arc<GpuPipeline>,
    repository: Arc<dyn ModelRepository>,
    tick: tokio::task::JoinHandle<()>,
}

impl Card {
    /// The engine over the repository at `models`, `preload` loaded at its start, under the
    /// settings an install has (executor `auto`).
    pub async fn start(models: &Path, preload: &[String]) -> Self {
        Self::open(models, preload, None).await
    }

    /// [`Card::start`], and the clips of `clips` taken where it is given.
    async fn open(models: &Path, preload: &[String], clips: Option<&clips::Taken>) -> Self {
        // why a branch failed is only in the engine's log: its answer has the reason's name
        let log = tracing_subscriber::fmt().with_max_level(tracing::Level::WARN);
        let _ = log.with_test_writer().try_init();
        let models = models.to_str().expect("a UTF-8 path").to_owned();
        let trt = gpu_parity::inputs::optional("OP_TRT_LIB_DIR");
        let settings = Settings::from_lookup(&|name| match name {
            "OP_FRAME_ENGINE_MODEL_DIR" => Some(models.clone()),
            "OP_FRAME_ENGINE_PRELOAD" => Some(preload.join(",")),
            "OP_FRAME_ENGINE_TRT_LIB_DIR" => trt.clone(),
            name => clips.and_then(|clips| clips.setting(name)),
        })
        .expect("the settings");
        let dictionary = repository_root().join("models/paddleocr_rec_trt_uint8/ppocrv6_dict.txt");
        let mut made = None;
        let host = Host::over(Files::new(), PATIENT, |metrics: Arc<Metrics>, config| {
            let pipeline =
                GpuPipeline::start_reading(&settings, Arc::clone(&metrics), None, &dictionary)
                    .expect("the card starts");
            let pipeline = Arc::new(pipeline);
            let repository = pipeline.repository().expect("a model repository");
            made = Some((Arc::clone(&pipeline), Arc::clone(&repository)));
            let desk = clips.map(|clips| Arc::new(clips.desk(&settings, &pipeline)));
            let lookup = |name: &str| clips.and_then(|clips| clips.setting(name));
            let vision = Vision::from_settings(&settings, &lookup).expect("the task layer");
            let (front, handle) = Front::with_repository(pipeline, metrics, config, repository);
            (front.with_vision(Arc::new(vision)).with_clips(desk), handle)
        })
        .await;
        let (pipeline, repository) = made.expect("the front was built");
        pipeline.check().await;
        let tick = tokio::spawn({
            let pipeline = Arc::clone(&pipeline);
            async move {
                let every = Duration::from_secs(1);
                frame_engine::health::run(&*pipeline, every, std::future::pending()).await;
            }
        });
        let channel = host.channel(host.addr).await;
        Self {
            host,
            channel,
            pipeline,
            repository,
            tick,
        }
    }

    pub fn vision(&self) -> VisionServiceClient<Channel> {
        VisionServiceClient::new(self.channel.clone())
            .max_decoding_message_size(MESSAGE_BYTES)
            .max_encoding_message_size(MESSAGE_BYTES)
    }

    /// The photos the engine has answered, as a scrape reads them.
    pub fn photos_answered(&self) -> u64 {
        self.host
            .metrics
            .render()
            .lines()
            .filter(|line| line.starts_with("op_frame_engine_images_total{"))
            .map(|line| {
                let value = line.rsplit(' ').next().expect("a value");
                value.parse::<u64>().expect("a count")
            })
            .sum()
    }

    /// `ModelInfer` of `model`, signed as the operator.
    pub async fn infer(&self, model: &str, inputs: Vec<Input>) -> Outputs {
        let mut request = ModelInferRequest {
            model_name: model.to_owned(),
            ..Default::default()
        };
        for (name, datatype, shape, bytes) in inputs {
            request.inputs.push(InferInputTensor {
                name: name.to_owned(),
                datatype: datatype.to_owned(),
                shape,
                ..Default::default()
            });
            request.raw_input_contents.push(bytes);
        }
        let answer = GrpcInferenceServiceClient::new(self.channel.clone())
            .max_decoding_message_size(MESSAGE_BYTES)
            .max_encoding_message_size(MESSAGE_BYTES)
            .model_infer(call(request))
            .await
            .unwrap_or_else(|status| panic!("ModelInfer {model}: {status}"))
            .into_inner();
        let outputs = answer.outputs.into_iter().zip(answer.raw_output_contents);
        Outputs(
            outputs
                .map(|(tensor, bytes)| {
                    let output = Output {
                        datatype: tensor.datatype,
                        shape: tensor.shape,
                        bytes,
                    };
                    (tensor.name, output)
                })
                .collect(),
        )
    }

    /// Layer 1 of one photo: `plan` over `image`, with the boxes of a plan that takes them.
    pub async fn photo(&self, image: &Bytes, plan: &Value, boxes: Option<&[[f64; 4]]>) -> Outputs {
        let bytes_input = |name, value: &[u8]| (name, "BYTES", vec![1], pack(&[value]));
        let mut inputs = vec![
            bytes_input("image", image),
            bytes_input("plan", plan.to_string().as_bytes()),
        ];
        if let Some(boxes) = boxes {
            let values: Vec<u8> = boxes
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let rows = i64::try_from(boxes.len()).expect("a row count");
            inputs.push(("boxes", "FP64", vec![rows, 4], Bytes::from(values)));
        }
        let outputs = self.infer("frame_engine", inputs).await;
        assert_eq!(outputs.texts("status"), ["ok"], "layer 1 decode");
        let branches = outputs.texts("branch_status").concat();
        assert!(
            !branches.contains("error"),
            "a layer 1 branch failed: {branches}"
        );
        outputs
    }

    /// Unloads every model before the process ends: a TensorRT engine still being dropped then
    /// races the library's exit teardown.
    pub async fn close(self) {
        self.tick.abort();
        let _ = self.tick.await;
        for entry in self.repository.index(true).await.expect("the index") {
            self.repository
                .unload(&entry.name)
                .await
                .unwrap_or_else(|e| panic!("{}: {e}", entry.name));
        }
        drop(self.pipeline);
    }
}

/// `message` signed as the operator, with a deadline.
pub fn call<T>(message: T) -> Request<T> {
    let mut request = signed("product", PRODUCT, message);
    request.set_timeout(CALL);
    request
}

/// The source of a request for the bytes of one file.
pub fn content(image: &Bytes) -> ImageSource {
    ImageSource {
        source: Some(Source::Content(image.clone())),
    }
}
