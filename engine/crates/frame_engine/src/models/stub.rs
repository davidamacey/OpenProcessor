//! A model family that needs no card and no weights: it answers every call with deterministic
//! tensors of the declared shapes, so the in-process path (queue, batcher, runner, answer) runs in
//! tests and in a start with `--pipeline stub`, as [`crate::stub`] does for the whole pipeline.
//!
//! [`answer`] is the one function that makes the numbers; a test double standing in for the model
//! server calls it too, so "the same answers through both fillings" compares real equality.

use std::sync::Arc;

use bytes::Bytes;
use gpu_frame::OutputTensor;
use gpu_runtime::{
    DeviceBackend, EvictingGovernor, Fault, Lease, LoadContext, LoadError, Model, ModelBuilder,
    ModelId, ModelRegistry,
};
use gpu_sched::Batch;

use super::job::{InferJob, Outputs, ShapeKey, datatype_size, rows};
use super::metrics::{Metered, ModelMetrics};
use crate::proto::DataType;
use crate::repository::{Families, FamilyError, LoadRequest};

/// One output tensor the stub gives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StubOutput {
    /// The output's name.
    pub name: String,
    /// The KServe datatype; the stub writes `FP32` and `UINT8` only.
    pub datatype: String,
    /// The shape after the batch dimension.
    pub trailing: Vec<i64>,
}

/// What the stub model is: the outputs it can give.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StubSpec {
    /// The outputs, in the model's order.
    pub outputs: Vec<StubOutput>,
    /// Device bytes the model leases from the ledger while it is loaded, as a family's session
    /// leases its arena; zero leases nothing.
    pub workspace_bytes: u64,
}

/// Why a call cannot be answered; the model's refusal, not a fault of the card.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    /// An output was asked for that the model does not have.
    #[error("unknown output {0:?}")]
    UnknownOutput(String),
    /// An input's bytes do not match its shape and datatype.
    #[error("input {name:?} holds {got} bytes but its shape and datatype call for {want:?}")]
    InputSize {
        /// The input.
        name: String,
        /// The bytes the slice holds.
        got: usize,
        /// The bytes the shape and datatype call for, if they are a size at all.
        want: Option<usize>,
    },
    /// The stub writes only `FP32` and `UINT8` tensors.
    #[error("the stub does not write {0} tensors")]
    Datatype(String),
}

/// The answer to a call of `rows` rows asking for `wanted`, in that order.
///
/// # Errors
///
/// An output the spec does not have, or a datatype the stub does not write.
pub fn answer(spec: &StubSpec, rows: i64, wanted: &[String]) -> Result<Outputs, Refusal> {
    wanted
        .iter()
        .map(|name| {
            let out = spec
                .outputs
                .iter()
                .find(|o| &o.name == name)
                .ok_or_else(|| Refusal::UnknownOutput(name.clone()))?;
            tensor(out, rows)
        })
        .collect()
}

fn tensor(out: &StubOutput, rows: i64) -> Result<OutputTensor, Refusal> {
    let width: usize = out
        .trailing
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(0))
        .product();
    let rows_n = usize::try_from(rows).unwrap_or(0);
    // the value of cell `c` of row `r`: a function of the output's name and the cell only, so a
    // row's numbers do not depend on the batch it was in
    let seed = out.name.len();
    let cell = |r: usize, c: usize| (r * 31 + c + seed) % 97;
    let mut data = Vec::new();
    match out.datatype.as_str() {
        "FP32" => {
            for r in 0..rows_n {
                for c in 0..width {
                    data.extend_from_slice(&(cell(r, c) as f32 / 97.0).to_le_bytes());
                }
            }
        }
        "UINT8" => {
            for r in 0..rows_n {
                for c in 0..width {
                    data.push(u8::try_from(cell(r, c)).unwrap_or(0));
                }
            }
        }
        other => return Err(Refusal::Datatype(other.to_owned())),
    }
    let mut shape = vec![rows];
    shape.extend_from_slice(&out.trailing);
    Ok(OutputTensor {
        name: out.name.clone(),
        datatype: out.datatype.clone(),
        shape,
        data: Bytes::from(data),
    })
}

/// Check a job's inputs against their shapes: what a family's `run` does before it reads them.
fn check_inputs(job: &InferJob) -> Result<(), Refusal> {
    for input in &job.inputs {
        let want = input.expected_bytes();
        if want != Some(input.len) || datatype_size(&input.datatype).is_none() {
            return Err(Refusal::InputSize {
                name: input.name.clone(),
                got: input.len,
                want,
            });
        }
    }
    Ok(())
}

/// The families of a stub engine: every model of the repository loads as the stub family, whose
/// outputs are the ones its `config.pbtxt` declares. It reads no weights and runs no kernel, so a
/// repository of configs alone (the tracked `models/` folders, or a test's) can be loaded,
/// unloaded and listed through the same [`crate::repository::NativeRepository`] as the real one.
pub struct StubFamilies {
    governor: Arc<EvictingGovernor>,
    metrics: ModelMetrics,
    workspace_bytes: u64,
}

impl StubFamilies {
    /// The stub family over `governor`, counting loads in `metrics`.
    pub fn new(governor: Arc<EvictingGovernor>, metrics: ModelMetrics) -> Self {
        Self {
            governor,
            metrics,
            workspace_bytes: 0,
        }
    }

    /// The same, each model leasing `bytes` from the ledger while loaded, so a card too small for
    /// it refuses the load as the real families do.
    #[must_use]
    pub fn leasing(mut self, bytes: u64) -> Self {
        self.workspace_bytes = bytes;
        self
    }
}

/// The KServe name of a config's data type (`TYPE_FP32` is `FP32`).
fn kserve_datatype(data_type: i32) -> String {
    DataType::try_from(data_type)
        .map_or("INVALID", |t| t.as_str_name())
        .trim_start_matches("TYPE_")
        .to_owned()
}

impl<D: DeviceBackend> Families<D> for StubFamilies {
    fn load(
        &self,
        registry: &ModelRegistry<D>,
        request: LoadRequest<'_>,
    ) -> Result<(), FamilyError> {
        let outputs = request
            .config
            .proto()
            .output
            .iter()
            .map(|o| StubOutput {
                name: o.name.clone(),
                datatype: kserve_datatype(o.data_type),
                trailing: o.dims.clone(),
            })
            .collect();
        let spec = StubSpec {
            outputs,
            workspace_bytes: self.workspace_bytes,
        };
        registry
            .load(
                &ModelId::new(request.name),
                Metered::new(
                    StubBuilder::new(spec, Arc::clone(&self.governor)),
                    request.name,
                    self.metrics.clone(),
                ),
                request.batcher,
            )
            .map_err(FamilyError::Registry)
    }
}

/// Builds the stub model; it reads no weights.
pub struct StubBuilder {
    spec: StubSpec,
    governor: Arc<EvictingGovernor>,
}

impl StubBuilder {
    /// A builder of the model `spec` describes; its workspace is leased from `governor`.
    pub fn new(spec: StubSpec, governor: Arc<EvictingGovernor>) -> Self {
        Self { spec, governor }
    }
}

impl<D: DeviceBackend> ModelBuilder<D> for StubBuilder {
    type Model = StubModel<D>;

    fn build(&self, ctx: &LoadContext<'_, D>) -> Result<Self::Model, LoadError> {
        let lease = match self.spec.workspace_bytes {
            0 => None,
            bytes => Some(self.governor.lease_workspace(ctx.id, bytes)?),
        };
        Ok(StubModel {
            spec: self.spec.clone(),
            _lease: lease,
            _device: Arc::clone(ctx.device),
        })
    }
}

/// The stub model: answers each call of a batch by itself, in order.
pub struct StubModel<D: DeviceBackend> {
    spec: StubSpec,
    _lease: Option<Lease>,
    _device: Arc<D>,
}

impl<D: DeviceBackend> Model<D> for StubModel<D> {
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(&mut self, batch: &Batch<InferJob, ShapeKey>) -> Result<Vec<Outputs>, Fault> {
        let mut answers = Vec::with_capacity(batch.items.len());
        for item in &batch.items {
            let job = &item.item;
            job.wait_ready().map_err(Fault::Failed)?;
            check_inputs(job).map_err(|e| Fault::Failed(e.to_string()))?;
            answers.push(
                answer(&self.spec, rows(&job.inputs), &job.outputs)
                    .map_err(|e| Fault::Failed(e.to_string()))?,
            );
        }
        Ok(answers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> StubSpec {
        StubSpec {
            outputs: vec![
                StubOutput {
                    name: "output0".into(),
                    datatype: "FP32".into(),
                    trailing: vec![3, 2],
                },
                StubOutput {
                    name: "mask".into(),
                    datatype: "UINT8".into(),
                    trailing: vec![4],
                },
            ],
            workspace_bytes: 0,
        }
    }

    fn names(of: &[&str]) -> Vec<String> {
        of.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn the_answer_has_the_declared_shapes_in_the_asked_order() {
        let got = answer(&spec(), 2, &names(&["mask", "output0"])).expect("answers");
        assert_eq!(got[0].name, "mask");
        assert_eq!((got[0].shape.clone(), got[0].data.len()), (vec![2, 4], 8));
        assert_eq!(got[1].shape, [2, 3, 2]);
        assert_eq!(got[1].data.len(), 2 * 3 * 2 * 4);
    }

    #[test]
    fn a_rows_numbers_do_not_depend_on_the_batch_it_was_in() {
        let one = answer(&spec(), 1, &names(&["output0"])).expect("one");
        let two = answer(&spec(), 2, &names(&["output0"])).expect("two");
        assert_eq!(&two[0].data[..one[0].data.len()], one[0].data.as_ref());
        assert_ne!(
            &two[0].data[..one[0].data.len()],
            &two[0].data[one[0].data.len()..],
            "rows differ from each other"
        );
    }

    #[test]
    fn an_unknown_output_or_datatype_is_refused() {
        assert_eq!(
            answer(&spec(), 1, &names(&["nope"])),
            Err(Refusal::UnknownOutput("nope".into()))
        );
        let mut bad = spec();
        bad.outputs[0].datatype = "FP16".into();
        assert_eq!(
            answer(&bad, 1, &names(&["output0"])),
            Err(Refusal::Datatype("FP16".into()))
        );
    }
}
