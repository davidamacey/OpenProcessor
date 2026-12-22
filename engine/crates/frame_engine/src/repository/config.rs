//! The reader of `models/<name>/config.pbtxt` (plan 6.4): protobuf text format, parsed against
//! the vendored `model_config.proto` with `prost-reflect`, then held to the subset the engine
//! serves.
//!
//! * **Parse.** [`DynamicMessage::parse_text_format`] (prost-reflect 0.16.5, feature
//!   `text-format`) reads the file against the descriptor `build.rs` embeds from
//!   `gpu_frame/proto/model_config.proto`, the same proto the KServe messages come from, so the
//!   file and the `ModelConfig` call are one schema (upstream tag r26.11).
//! * **Subset.** Every field the file *sets* is looked up in the subset table; one outside it refuses
//!   the model, naming the field's path. A field left at its default is not set (proto3) and costs
//!   nothing. What the subset leaves out is what the native runtime does not build (sequence and
//!   ensemble schedulers, response cache, `model_warmup`, priority levels, `KIND_CPU`, ...): a
//!   config that asks for it fails closed instead of being served differently.
//! * **Values.** Inside the subset a few values are refused too (`preserve_ordering: true`,
//!   `timeout_action: DELAY`, an unbounded queue is never made): the batcher the plan builds
//!   (`gpu_sched::BatcherCore`, plan 6.2) does not implement them.

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Duration;

use gpu_sched::{BatcherConfig, BatcherConfigError};
use prost_reflect::{DescriptorPool, DynamicMessage, Value};

use crate::models::job::datatype_size;
use crate::proto::model_instance_group::Kind as InstanceKind;
use crate::proto::model_queue_policy::TimeoutAction;
use crate::proto::{DataType, ModelConfig, ModelDynamicBatching, ModelInput, ModelOutput};
use crate::wire::contract::{Tensor, TensorModel};

/// The file descriptor set of `grpc_service.proto` and `model_config.proto`, compiled by `build.rs`.
static DESCRIPTORS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inference.fds"));

/// Items each class of a model's queue may hold when its config names no `max_queue_size`.
/// The proto's default is an unbounded queue; every queue here is bounded.
pub const DEFAULT_MAX_QUEUE_SIZE: usize = 4096;

/// One node of the accepted subset: a field taken whole, or a message whose own fields are listed.
enum Node {
    Leaf,
    Message(&'static [(&'static str, Self)]),
}

use Node::{Leaf, Message};

const TENSOR: &[(&str, Node)] = &[("name", Leaf), ("data_type", Leaf), ("dims", Leaf)];

const QUEUE_POLICY: &[(&str, Node)] = &[
    ("timeout_action", Leaf),
    ("default_timeout_microseconds", Leaf),
    ("allow_timeout_override", Leaf),
    ("max_queue_size", Leaf),
];

const DYNAMIC_BATCHING: &[(&str, Node)] = &[
    ("preferred_batch_size", Leaf),
    ("max_queue_delay_microseconds", Leaf),
    ("preserve_ordering", Leaf),
    ("default_queue_policy", Message(QUEUE_POLICY)),
];

/// The fields of `ModelConfig` the engine serves. `optimization.cuda` is accepted and ignored: it
/// tunes `TensorRT`'s streams, and the native runtime has its own CUDA graphs per shape.
const MODEL: &[(&str, Node)] = &[
    ("name", Leaf),
    ("platform", Leaf),
    ("backend", Leaf),
    ("max_batch_size", Leaf),
    (
        "version_policy",
        Message(&[("latest", Message(&[("num_versions", Leaf)]))]),
    ),
    ("input", Message(TENSOR)),
    ("output", Message(TENSOR)),
    ("dynamic_batching", Message(DYNAMIC_BATCHING)),
    (
        "instance_group",
        Message(&[("count", Leaf), ("kind", Leaf), ("gpus", Leaf)]),
    ),
    (
        "optimization",
        Message(&[(
            "cuda",
            Message(&[("graphs", Leaf), ("busy_wait_events", Leaf)]),
        )]),
    ),
    ("parameters", Leaf),
];

/// Why a config was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    /// The text is not a `ModelConfig` in protobuf text format.
    #[error("not a model config: {0}")]
    Parse(String),
    /// A field the file sets is not in the subset the engine serves.
    #[error("{path} is set, and the engine does not serve it (outside the supported subset)")]
    OutsideSubset {
        /// The field, from the config's root (`dynamic_batching.priority_levels`).
        path: String,
    },
    /// A field of the subset holds a value the engine does not serve, or one that contradicts
    /// another field.
    #[error("{field}: {reason}")]
    Invalid {
        /// The field.
        field: &'static str,
        /// Why.
        reason: String,
    },
    /// The batcher settings the config yields cannot drive a batcher.
    #[error("batcher settings: {0}")]
    Batcher(#[from] BatcherConfigError),
}

/// The KServe name of a config's data type (`TYPE_FP32` is `FP32`).
pub(crate) fn kserve_datatype(data_type: i32) -> String {
    DataType::try_from(data_type)
        .map_or("INVALID", |t| t.as_str_name())
        .trim_start_matches("TYPE_")
        .to_owned()
}

fn invalid(field: &'static str, reason: impl Into<String>) -> ConfigError {
    ConfigError::Invalid {
        field,
        reason: reason.into(),
    }
}

/// A `config.pbtxt` that parsed and stayed inside the subset.
#[derive(Debug, Clone, PartialEq)]
pub struct ServingConfig {
    proto: ModelConfig,
}

/// Read `text` as a model config and hold it to the subset.
///
/// # Errors
///
/// [`ConfigError`] naming what was refused.
pub fn parse(text: &str) -> Result<ServingConfig, ConfigError> {
    let desc = pool()?
        .get_message_by_name("inference.ModelConfig")
        .ok_or_else(|| ConfigError::Parse("the embedded schema has no ModelConfig".to_owned()))?;
    let message = DynamicMessage::parse_text_format(desc, &colon_before_lists(text))
        .map_err(|e| ConfigError::Parse(e.to_string()))?;
    check_subset(&message, MODEL, "")?;
    let proto = message
        .transcode_to::<ModelConfig>()
        .map_err(|e| ConfigError::Parse(e.to_string()))?;
    let config = ServingConfig { proto };
    config.validate()?;
    Ok(config)
}

/// The shipped configs write a list of messages as `input [ { ... } ]`, with no colon. The text
/// format allows that (the colon is optional before a message list,
/// <https://protobuf.dev/reference/protobuf/textformat-spec/>) but prost-reflect 0.16.5 asks for
/// `:`, `{` or `<` after a field name. This puts the colon in where a `[` follows a field name,
/// leaving strings and comments alone; the meaning is the same.
fn colon_before_lists(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut last_significant = None;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '#' => {
                out.push(c);
                for n in chars.by_ref() {
                    out.push(n);
                    if n == '\n' {
                        break;
                    }
                }
                continue;
            }
            '"' | '\'' => {
                out.push(c);
                while let Some(n) = chars.next() {
                    out.push(n);
                    if n == '\\' {
                        out.extend(chars.next());
                    } else if n == c {
                        break;
                    }
                }
                last_significant = Some(c);
                continue;
            }
            '[' if last_significant
                .is_some_and(|p: char| p.is_ascii_alphanumeric() || p == '_') =>
            {
                out.push(':');
            }
            _ => {}
        }
        if !c.is_whitespace() {
            last_significant = Some(c);
        }
        out.push(c);
    }
    out
}

fn pool() -> Result<&'static DescriptorPool, ConfigError> {
    static POOL: OnceLock<Result<DescriptorPool, String>> = OnceLock::new();
    POOL.get_or_init(|| DescriptorPool::decode(DESCRIPTORS).map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| ConfigError::Parse(format!("the embedded schema is invalid: {e}")))
}

fn check_subset(
    message: &DynamicMessage,
    allowed: &[(&str, Node)],
    prefix: &str,
) -> Result<(), ConfigError> {
    for (field, value) in message.fields() {
        let path = format!("{prefix}{}", field.name());
        let Some((_, node)) = allowed.iter().find(|(name, _)| *name == field.name()) else {
            return Err(ConfigError::OutsideSubset { path });
        };
        let Message(inner) = node else { continue };
        let nested = format!("{path}.");
        match value {
            Value::Message(m) => check_subset(m, inner, &nested)?,
            Value::List(items) => {
                for item in items {
                    if let Value::Message(m) = item {
                        check_subset(m, inner, &nested)?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

impl ServingConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        let c = &self.proto;
        if c.name.is_empty() {
            return Err(invalid("name", "a model config names its model"));
        }
        if c.max_batch_size < 0 {
            return Err(invalid("max_batch_size", "cannot be negative"));
        }
        for (field, tensors) in [
            (
                "input",
                c.input
                    .iter()
                    .map(|t| (&t.name, &t.dims))
                    .collect::<Vec<_>>(),
            ),
            (
                "output",
                c.output.iter().map(|t| (&t.name, &t.dims)).collect(),
            ),
        ] {
            let mut seen = std::collections::BTreeSet::new();
            for (name, dims) in tensors {
                if name.is_empty() || !seen.insert(name.as_str()) {
                    return Err(invalid(
                        field,
                        format!("tensor {name:?} is unnamed or listed twice"),
                    ));
                }
                if dims.iter().any(|&d| d == 0 || d < -1) {
                    return Err(invalid(
                        field,
                        format!("{name}: dims must be positive or -1"),
                    ));
                }
            }
        }
        if c.instance_group.len() > 1 {
            return Err(invalid(
                "instance_group",
                "one instance group; the runtime has one runner per model and card",
            ));
        }
        for group in &c.instance_group {
            let kind = InstanceKind::try_from(group.kind).ok();
            if !matches!(kind, Some(InstanceKind::Auto | InstanceKind::Gpu)) {
                return Err(invalid(
                    "instance_group.kind",
                    "only KIND_GPU (or KIND_AUTO) is served",
                ));
            }
            if group.count < 0 || group.gpus.iter().any(|&g| g < 0) {
                return Err(invalid(
                    "instance_group",
                    "count and gpus cannot be negative",
                ));
            }
        }
        if let Some(b) = self.dynamic_batching() {
            if c.max_batch_size == 0 {
                return Err(invalid(
                    "dynamic_batching",
                    "needs max_batch_size above zero",
                ));
            }
            if b.preserve_ordering {
                return Err(invalid(
                    "dynamic_batching.preserve_ordering",
                    "true is not built",
                ));
            }
            if let Some(q) = &b.default_queue_policy
                && TimeoutAction::try_from(q.timeout_action).ok() != Some(TimeoutAction::Reject)
            {
                return Err(invalid(
                    "dynamic_batching.default_queue_policy.timeout_action",
                    "only REJECT is built",
                ));
            }
        }
        self.batcher().map(drop)
    }

    fn dynamic_batching(&self) -> Option<&ModelDynamicBatching> {
        match &self.proto.scheduling_choice {
            Some(crate::proto::model_config::SchedulingChoice::DynamicBatching(b)) => Some(b),
            _ => None,
        }
    }

    /// The model's repository name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.proto.name
    }

    /// `platform` or, when it is empty, `backend`: what the model says it is served by.
    #[must_use]
    pub fn platform(&self) -> &str {
        if self.proto.platform.is_empty() {
            &self.proto.backend
        } else {
            &self.proto.platform
        }
    }

    /// The config as the KServe `ModelConfig` call answers it.
    #[must_use]
    pub fn proto(&self) -> &ModelConfig {
        &self.proto
    }

    /// The model as the tensor front tables it (`tensor_models` of the contract): its name, batch
    /// limit and tensors, each datatype as KServe names it and each shape without the batch
    /// dimension. `scripts/codegen/frame_engine_contract.py` writes the contract's table from the
    /// same files with the client package's `ModelConfig`, so a shipped model gets the same answer here.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Invalid`] when the model has no input or no output, or a tensor's datatype
    /// has no fixed size (a string tensor cannot travel as raw contents).
    pub fn tensor_model(&self) -> Result<TensorModel, ConfigError> {
        let c = &self.proto;
        if c.input.is_empty() || c.output.is_empty() {
            return Err(invalid(
                "input",
                "a tensor model has an input and an output",
            ));
        }
        let tensor = |name: &str, data_type: i32, dims: &[i64]| {
            let datatype = kserve_datatype(data_type);
            if datatype_size(&datatype).is_none() {
                return Err(invalid(
                    "data_type",
                    format!("{name}: {datatype} has no fixed size"),
                ));
            }
            Ok(Tensor {
                name: name.to_owned(),
                datatype,
                shape: dims.to_vec(),
            })
        };
        Ok(TensorModel {
            name: c.name.clone(),
            max_batch_size: i64::from(c.max_batch_size),
            inputs: c
                .input
                .iter()
                .map(|t: &ModelInput| tensor(&t.name, t.data_type, &t.dims))
                .collect::<Result<_, _>>()?,
            outputs: c
                .output
                .iter()
                .map(|t: &ModelOutput| tensor(&t.name, t.data_type, &t.dims))
                .collect::<Result<_, _>>()?,
        })
    }

    /// The runners the config asks for (`instance_group.count`, one when it says nothing).
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn instance_count(&self) -> u32 {
        self.proto
            .instance_group
            .first()
            .map_or(1, |g| u32::try_from(g.count).unwrap_or(0).max(1))
    }

    /// The `parameters` the config carries, by key.
    #[must_use]
    pub fn parameters(&self) -> BTreeMap<&str, &str> {
        self.proto
            .parameters
            .iter()
            .map(|(k, v)| (k.as_str(), v.string_value.as_str()))
            .collect()
    }

    /// The batcher the config describes: `max_batch_size` (1 when the model does not batch), the
    /// preferred sizes, the queue delay and the queue bound.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when a size is not a size or the settings cannot drive a batcher.
    pub fn batcher(&self) -> Result<BatcherConfig, ConfigError> {
        let max_batch = u32::try_from(self.proto.max_batch_size).unwrap_or(0).max(1);
        let Some(b) = self.dynamic_batching() else {
            return Ok(Self::validated(BatcherConfig {
                preferred_batch_sizes: Vec::new(),
                max_batch,
                max_queue_delay: Duration::ZERO,
                max_queue_size: DEFAULT_MAX_QUEUE_SIZE,
            })?);
        };
        let preferred = b
            .preferred_batch_size
            .iter()
            .map(|&s| u32::try_from(s))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                invalid(
                    "dynamic_batching.preferred_batch_size",
                    "a size cannot be negative",
                )
            })?;
        let bound = b
            .default_queue_policy
            .as_ref()
            .map_or(0, |q| q.max_queue_size);
        Ok(Self::validated(BatcherConfig {
            preferred_batch_sizes: preferred,
            max_batch,
            max_queue_delay: Duration::from_micros(b.max_queue_delay_microseconds),
            max_queue_size: if bound == 0 {
                DEFAULT_MAX_QUEUE_SIZE
            } else {
                usize::try_from(bound).unwrap_or(usize::MAX)
            },
        })?)
    }

    fn validated(cfg: BatcherConfig) -> Result<BatcherConfig, BatcherConfigError> {
        cfg.validate()?;
        Ok(cfg)
    }
}
