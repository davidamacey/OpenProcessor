//! An NCHW `f32` tensor and a set of named checkpoint tensors.

use std::collections::BTreeMap;

use crate::weights::LoadError;

/// A dense tensor, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    /// The dimensions, `[n, c, h, w]` for an image tensor.
    pub shape: Vec<usize>,
    /// The values.
    pub data: Vec<f32>,
}

impl Tensor {
    /// A tensor of `shape` over `data`.
    ///
    /// # Panics
    ///
    /// When the data does not fill the shape.
    #[must_use]
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "shape {shape:?}"
        );
        Self { shape, data }
    }

    /// `[n, c, h, w]`.
    ///
    /// # Panics
    ///
    /// When the tensor is not four-dimensional.
    #[must_use]
    pub fn dims(&self) -> (usize, usize, usize, usize) {
        match self.shape[..] {
            [n, c, h, w] => (n, c, h, w),
            _ => panic!("expected an NCHW tensor, got {:?}", self.shape),
        }
    }
}

/// The tensors of a checkpoint by name, in the checkpoint's layouts.
#[derive(Debug, Clone, Default)]
pub struct Weights(BTreeMap<String, Tensor>);

impl Weights {
    /// An empty set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a tensor.
    pub fn insert(&mut self, name: &str, tensor: Tensor) {
        self.0.insert(name.to_owned(), tensor);
    }

    /// The tensor `name`.
    ///
    /// # Panics
    ///
    /// When it is not in the set (the reference is for tests and tools, which hold a verified
    /// checkpoint).
    #[must_use]
    pub fn get(&self, name: &str) -> &Tensor {
        self.0
            .get(name)
            .unwrap_or_else(|| panic!("no tensor `{name}`"))
    }

    /// Every tensor of a safetensors file, `F32` only.
    ///
    /// # Errors
    ///
    /// [`LoadError`] for a file that does not map or a tensor that is not `F32`.
    pub fn read(path: &std::path::Path) -> Result<Self, LoadError> {
        let file = gpu_runtime::WeightFile::open(path)?;
        let tensors = file.tensors()?;
        let mut set = Self::new();
        for (name, view) in tensors.tensors() {
            if view.dtype() != gpu_runtime::Dtype::F32 {
                return Err(LoadError::Tensor {
                    name,
                    reason: "not F32".to_owned(),
                });
            }
            let data = gpu_runtime::checkpoint::f32_le(view.data());
            set.insert(&name, Tensor::new(view.shape().to_vec(), data));
        }
        Ok(set)
    }
}
