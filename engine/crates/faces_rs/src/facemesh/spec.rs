//! The landmarker's graph, read from the manifest's `spec` and checked, and the tensors it implies.

use std::collections::BTreeMap;

use super::mesh::LANDMARK_VALUES;
use crate::SpecError;
use crate::graph::GraphSpec;
use crate::manifest::Manifest;
use crate::weights::TensorPlan;

/// The landmarker's graph and the shape of every tensor of its file.
#[derive(Debug, Clone, PartialEq)]
pub struct FacemeshSpec {
    /// The operator list.
    pub graph: GraphSpec,
    /// The shape of every weight tensor, from the manifest.
    pub shapes: BTreeMap<String, Vec<usize>>,
    /// The side of the square input.
    pub side: usize,
}

impl FacemeshSpec {
    /// Reads and checks the spec of a manifest.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for another family, [`SpecError::Spec`] for a malformed or
    /// inconsistent attribute and [`SpecError::NotBuilt`] for a form of the model this crate does not
    /// build.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        let graph: GraphSpec = manifest.spec_of("facemesh_v2")?;
        let shapes: BTreeMap<String, Vec<usize>> = manifest
            .tensors
            .iter()
            .map(|(n, t)| (n.clone(), t.shape.clone()))
            .collect();
        let side = check(&graph, manifest, &shapes)?;
        Ok(Self {
            graph,
            shapes,
            side,
        })
    }

    /// The checkpoint tensors the landmarker needs, with their shapes.
    #[must_use]
    pub fn tensors(&self) -> Vec<TensorPlan> {
        tensors(self)
    }
}

/// The checkpoint tensors the landmarker of `spec` needs, with their shapes.
#[must_use]
pub fn tensors(spec: &FacemeshSpec) -> Vec<TensorPlan> {
    spec.shapes
        .iter()
        .map(|(name, shape)| TensorPlan::new(name.clone(), shape))
        .collect()
}

fn check(
    graph: &GraphSpec,
    manifest: &Manifest,
    shapes: &BTreeMap<String, Vec<usize>>,
) -> Result<usize, SpecError> {
    let bad = |reason: String| Err(SpecError::Spec(reason));
    if graph.graph != "tflite" || graph.layout != "NHWC" {
        return bad(format!("a {} graph in {}", graph.graph, graph.layout));
    }
    let [1, h, w, 3] = graph.input.shape[..] else {
        return bad(format!(
            "input {:?}, [1, h, w, 3] expected",
            graph.input.shape
        ));
    };
    if h != w || h % 2 != 0 || manifest.input_shape != [h, w, 3] {
        return Err(SpecError::NotBuilt(format!(
            "a landmarker of {h} x {w} pixels (manifest input {:?}), an even square is built",
            manifest.input_shape
        )));
    }
    if !manifest.class_names.is_empty() {
        return bad("the landmarker classifies nothing, it has no class names".into());
    }
    let names: Vec<&str> = graph.outputs.iter().map(|o| o.name.as_str()).collect();
    if names != ["face_landmarks", "presence"] {
        return bad(format!(
            "outputs {names:?}, [face_landmarks, presence] expected"
        ));
    }
    let sizes: Vec<usize> = graph
        .outputs
        .iter()
        .map(|o| o.shape.iter().product())
        .collect();
    if sizes != [LANDMARK_VALUES, 1] || graph.outputs[1].apply.as_deref() != Some("sigmoid") {
        return bad(format!(
            "output sizes {sizes:?}, the presence is a sigmoid of one logit"
        ));
    }
    let wanted = graph.weight_names();
    if let Some(name) = shapes.keys().find(|n| !wanted.contains(n.as_str())) {
        return bad(format!(
            "`{name}` is in the manifest but no operator reads it"
        ));
    }
    if let Some(name) = wanted.iter().find(|n| !shapes.contains_key(**n)) {
        return bad(format!(
            "an operator reads `{name}`, which the manifest does not list"
        ));
    }
    Ok(h)
}
