//! `ModelInfer` for the tensor models (card P4.4): every model of the native families (the text
//! towers, detectors, SCRFD, ArcFace, PP-OCR, the image encoders, the plate reader), called as plain
//! tensor models beside `frame_engine`. A request carries its inputs in `raw_input_contents`, one entry
//! per input in the order of `inputs`, each the tensor's elements little-endian, row-major, no
//! padding; the answer carries its outputs the same way in `raw_output_contents`
//! (Open Inference Protocol, `inference_grpc.md`, "Raw contents"; the models' tensor table is
//! `tensor_models` in `contracts/json/frame_engine_v1.json`).
//!
//! The front checks the request against the table before anything runs: the number, names,
//! datatypes and shapes of the inputs (the first dimension is the batch, from 1 to the model's
//! `max_batch_size`), the batch of every input, and the byte size of each raw entry. Every refusal
//! is `INVALID_ARGUMENT` with the contract's message. What runs the model is the pipeline's
//! [`Pipeline::infer_tensors`]; a failure maps to the status the photos' failures have, and the
//! answer is checked against the table again, since a model that answers another datatype or shape
//! than its configuration says is the engine's fault (`INTERNAL`), not the caller's.
//!
//! A tensor call takes no slot of the photo cap (`OP_FRAME_ENGINE_MAX_IN_FLIGHT`): a text query or
//! a probe of a model must not be refused because photos fill it. It is bounded by the request deadline and by the
//! model's own queue, which answers `RESOURCE_EXHAUSTED` when full.

use std::sync::Arc;
use std::time::Instant;

use gpu_frame::{CallTurn, OutputTensor};
use tonic::Status;

use super::Front;
use super::response::failure_status;
use crate::admission::RequestClock;
use crate::models::job::datatype_size;
use crate::pipeline::{HostTensor, Pipeline, TensorCall};
use crate::proto::model_infer_response::InferOutputTensor;
use crate::proto::{ModelInferRequest, ModelInferResponse};
use crate::wire::contract::{Contract, Tensor, TensorModel, contract};
use crate::wire::request::RequestError;

/// A request that passed the table: the call and the rows it carries.
#[derive(Debug)]
struct Checked {
    call: TensorCall,
    rows: i64,
}

fn shape_text(shape: &[i64]) -> String {
    let items: Vec<String> = shape.iter().map(i64::to_string).collect();
    format!("[{}]", items.join(", "))
}

/// The text of tensor rule `id` with each `{key}` of `fields` filled in.
fn refusal(c: &Contract, id: &str, fields: &[(&str, &str)]) -> RequestError {
    let template = c
        .tensor_request_rules
        .iter()
        .find(|r| r.id == id)
        .map_or(id, |r| r.message.as_str());
    let text = fields
        .iter()
        .fold(template.to_owned(), |text, (key, value)| {
            text.replace(&format!("{{{key}}}"), value)
        });
    RequestError(text)
}

/// The elements of `declared` as a request states them: the batch first, then the table's shape.
fn declared_shape(declared: &Tensor) -> Vec<i64> {
    std::iter::once(-1)
        .chain(declared.shape.iter().copied())
        .collect()
}

/// Whether `shape` is the batch and then the table's dimensions (a `-1` there is any size of at
/// least one).
fn shape_fits(declared: &Tensor, shape: &[i64]) -> bool {
    let Some((_, rest)) = shape.split_first() else {
        return false;
    };
    rest.len() == declared.shape.len()
        && rest
            .iter()
            .zip(&declared.shape)
            .all(|(&got, &want)| if want < 0 { got >= 1 } else { got == want })
}

/// Bytes `shape` holds of `datatype`; `None` when the datatype has no fixed size or it overflows.
fn byte_size(datatype: &str, shape: &[i64]) -> Option<usize> {
    let size = datatype_size(datatype)?;
    shape.iter().try_fold(size, |acc, &d| {
        usize::try_from(d).ok().and_then(|d| acc.checked_mul(d))
    })
}

/// The declared input `declared` as `request` carries it, held to the table: its datatype, shape
/// and byte size. The rows are the batch dimension of the tensor.
fn input(
    c: &Contract,
    model: &TensorModel,
    request: &ModelInferRequest,
    declared: &Tensor,
) -> Result<(HostTensor, i64), RequestError> {
    let name = model.name.as_str();
    let Some(k) = request.inputs.iter().position(|t| t.name == declared.name) else {
        return Err(refusal(
            c,
            "tensor_missing_input",
            &[("name", &declared.name), ("model", name)],
        ));
    };
    let (tensor, raw) = (&request.inputs[k], &request.raw_input_contents[k]);
    if tensor.datatype != declared.datatype {
        return Err(refusal(
            c,
            "tensor_datatype",
            &[
                ("got", &tensor.datatype),
                ("want", &declared.datatype),
                ("name", &declared.name),
            ],
        ));
    }
    if !shape_fits(declared, &tensor.shape) {
        return Err(refusal(
            c,
            "tensor_shape",
            &[
                ("name", &declared.name),
                ("model", name),
                ("want", &shape_text(&declared_shape(declared))),
                ("got", &shape_text(&tensor.shape)),
            ],
        ));
    }
    let batch = tensor.shape[0];
    if !(1..=model.max_batch_size).contains(&batch) {
        return Err(refusal(
            c,
            "tensor_batch_size",
            &[("max", &model.max_batch_size.to_string()), ("model", name)],
        ));
    }
    let want = byte_size(&declared.datatype, &tensor.shape);
    if want != Some(raw.len()) {
        return Err(refusal(
            c,
            "tensor_byte_size",
            &[
                ("name", &declared.name),
                ("model", name),
                (
                    "want",
                    &want.map_or_else(|| "none".to_owned(), |w| w.to_string()),
                ),
                ("got", &raw.len().to_string()),
            ],
        ));
    }
    let host = HostTensor {
        name: declared.name.clone(),
        datatype: declared.datatype.clone(),
        shape: tensor.shape.clone(),
        data: raw.clone(),
    };
    Ok((host, batch))
}

/// The outputs `request` asks for: its list in its order, or every output of the model.
fn wanted_outputs(
    c: &Contract,
    model: &TensorModel,
    request: &ModelInferRequest,
) -> Result<Vec<String>, RequestError> {
    if request.outputs.is_empty() {
        return Ok(model.outputs.iter().map(|t| t.name.clone()).collect());
    }
    request
        .outputs
        .iter()
        .map(|wanted| {
            if model.outputs.iter().any(|d| d.name == wanted.name) {
                Ok(wanted.name.clone())
            } else {
                Err(refusal(
                    c,
                    "tensor_unknown_output",
                    &[("name", &wanted.name), ("model", &model.name)],
                ))
            }
        })
        .collect()
}

/// Check `request` against `model` and make the call.
fn check(
    c: &Contract,
    model: &TensorModel,
    request: &ModelInferRequest,
    deadline: tokio::time::Instant,
    turn: CallTurn,
) -> Result<Checked, RequestError> {
    let name = model.name.as_str();
    if request.raw_input_contents.len() != request.inputs.len()
        || request.inputs.iter().any(|t| t.contents.is_some())
    {
        return Err(RequestError(c.request_message("raw_contents_count", "")));
    }
    if request.inputs.len() != model.inputs.len() {
        return Err(refusal(
            c,
            "tensor_input_count",
            &[
                ("expected", &model.inputs.len().to_string()),
                ("got", &request.inputs.len().to_string()),
                ("model", name),
            ],
        ));
    }
    if let Some(unknown) = request
        .inputs
        .iter()
        .find(|t| !model.inputs.iter().any(|d| d.name == t.name))
    {
        return Err(refusal(
            c,
            "tensor_unknown_input",
            &[("name", &unknown.name), ("model", name)],
        ));
    }
    let mut inputs = Vec::with_capacity(model.inputs.len());
    let mut rows: Option<i64> = None;
    for declared in &model.inputs {
        let (host, batch) = input(c, model, request, declared)?;
        if rows.is_some_and(|first| first != batch) {
            return Err(refusal(
                c,
                "tensor_batch_mismatch",
                &[("name", &declared.name), ("model", name)],
            ));
        }
        rows = Some(batch);
        inputs.push(host);
    }
    Ok(Checked {
        call: TensorCall {
            model: model.name.clone(),
            inputs,
            outputs: wanted_outputs(c, model, request)?,
            deadline,
            turn,
        },
        rows: rows.unwrap_or(0),
    })
}

/// The response of `model` to `request`: the outputs in the order asked, each held to the table.
fn answer(
    c: &Contract,
    model: &TensorModel,
    request: &ModelInferRequest,
    wanted: &[String],
    rows: i64,
    mut got: Vec<OutputTensor>,
) -> Result<ModelInferResponse, Status> {
    let engine_error =
        |text: String| Status::internal(format!("{}{text}", c.model.engine_error_prefix));
    let mut response = ModelInferResponse {
        model_name: model.name.clone(),
        model_version: c.model.version.clone(),
        id: request.id.clone(),
        ..Default::default()
    };
    for name in wanted {
        let Some(at) = got.iter().position(|o| &o.name == name) else {
            return Err(engine_error(format!(
                "{}: output {name} is missing",
                model.name
            )));
        };
        let output = got.swap_remove(at);
        let declared = model
            .outputs
            .iter()
            .find(|d| &d.name == name)
            .ok_or_else(|| {
                engine_error(format!("{}: output {name} is not declared", model.name))
            })?;
        let want_shape: Vec<i64> = std::iter::once(rows)
            .chain(declared.shape.iter().copied())
            .collect();
        let sized = byte_size(&output.datatype, &output.shape) == Some(output.data.len());
        let shaped = output.shape.first() == Some(&rows) && shape_fits(declared, &output.shape);
        if output.datatype != declared.datatype || !shaped || !sized {
            return Err(engine_error(format!(
                "{}: output {name} is {} {} with {} bytes, the contract says {} {}",
                model.name,
                output.datatype,
                shape_text(&output.shape),
                output.data.len(),
                declared.datatype,
                shape_text(&want_shape),
            )));
        }
        response.outputs.push(InferOutputTensor {
            name: output.name,
            datatype: output.datatype,
            shape: output.shape,
            ..Default::default()
        });
        response.raw_output_contents.push(output.data);
    }
    Ok(response)
}

/// The tensor model `name`, when the contract pins it (a shipped model).
pub(super) fn shipped(name: &str) -> Option<&'static TensorModel> {
    contract().tensor_model(name)
}

/// The table a tensor call is held to: the contract's for a shipped model, the loaded config's for
/// a model the repository holds that the contract does not pin.
pub(super) enum Table {
    /// A shipped model: `tensor_models` of the contract, fixed at build time.
    Shipped(&'static TensorModel),
    /// A repository model: the table of its `config.pbtxt`.
    Held(Arc<TensorModel>),
}

impl std::ops::Deref for Table {
    type Target = TensorModel;

    fn deref(&self) -> &TensorModel {
        match self {
            Self::Shipped(model) => model,
            Self::Held(model) => model,
        }
    }
}

/// The metadata inputs or outputs of `tensors`: the batch dimension (`-1`) first, as the model
/// server states a batching model's tensors.
pub(super) fn metadata_shape(tensor: &Tensor) -> Vec<i64> {
    declared_shape(tensor)
}

impl<P: Pipeline> Front<P> {
    /// The table of tensor model `name`: the contract's when it pins the model (those answers are
    /// the shipped ones and stay as they are), else the repository's, which reads the model's own
    /// `config.pbtxt` so a promoted or bake-off model is served beside the shipped ones. `None`
    /// for a name neither holds; the plan model's name is never a tensor model.
    ///
    /// # Errors
    ///
    /// The repository's refusal of a config it cannot table (`INVALID_ARGUMENT`).
    pub(super) async fn tensor_table(&self, name: &str) -> Result<Option<Table>, Status> {
        if let Some(model) = shipped(name) {
            return Ok(Some(Table::Shipped(model)));
        }
        let Some(repository) = &self.state.repository else {
            return Ok(None);
        };
        if name == contract().model.name {
            return Ok(None);
        }
        Ok(repository.tensor_model(name).await?.map(Table::Held))
    }

    /// One tensor `ModelInfer`: the checks in the contract's `tensor_check_order` (the unknown
    /// model was answered before this), then the call, queued as `turn` says and bounded by the
    /// request's deadline.
    pub(super) async fn infer_tensor(
        &self,
        model: &TensorModel,
        request: ModelInferRequest,
        arrived: Instant,
        turn: CallTurn,
    ) -> Result<ModelInferResponse, Status> {
        let c = contract();
        let state = &self.state;
        let clock = RequestClock::start(arrived, state.request_deadline_seconds);
        let checked = check(
            c,
            model,
            &request,
            tokio::time::Instant::from_std(clock.deadline),
            turn,
        )
        .map_err(|e| Status::invalid_argument(e.to_string()))?;
        if !state.ready() || !state.pipeline.tensor_model_ready(&model.name) {
            return Err(Status::unavailable(format!(
                "model {} is not ready",
                crate::pyfmt::repr_str(&model.name)
            )));
        }
        let Checked { call, rows } = checked;
        let wanted = call.outputs.clone();
        let pipeline = Arc::clone(&state.pipeline);
        let outcome = tokio::time::timeout_at(
            tokio::time::Instant::from_std(clock.deadline),
            pipeline.infer_tensors(call),
        )
        .await;
        match outcome {
            Err(_elapsed) => {
                state.metrics.count_deadline("model");
                Err(Status::deadline_exceeded(format!(
                    "{}{}",
                    c.model.engine_error_prefix,
                    clock.exceeded_message("model")
                )))
            }
            Ok(Err(failure)) => Err(failure_status(failure, &state.metrics)),
            Ok(Ok(outputs)) => answer(c, model, &request, &wanted, rows, outputs),
        }
    }
}

#[cfg(test)]
mod families_tests;
#[cfg(test)]
mod tests;
