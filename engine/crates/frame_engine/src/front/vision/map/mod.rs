//! Pure functions from the engine's output tensors to the contract's messages, one per result. An
//! output that is missing or of another shape is a defect of the engine ([`MapFault`]), never an
//! empty answer. The product's readers of the same tensors are Python; generated goldens
//! (`tests/fixtures/vision/mapping/`) hold the two equal.
//!
//! | Module | Result |
//! |---|---|
//! | `boxes` | detections, and the filter of a box task |
//! | `people` | poses |
//! | `faces` | faces |
//! | `text` | text lines |
//! | `plates` | number plates |
//! | `vectors` | picture vectors, unit length |
//! | `classes` | classified regions |
//! | `status` | a photo's status and a branch's state as reasons |

mod boxes;
mod classes;
mod faces;
mod people;
mod plates;
mod status;
mod text;
mod vectors;

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1 as pb;

pub use self::boxes::{Filter, detections};
pub use self::classes::classes;
pub use self::faces::{FaceModels, faces};
pub use self::people::people;
pub use self::plates::plates;
pub use self::status::{branch_outcome, photo_refusal};
pub use self::text::{Floors, text};
pub use self::vectors::{box_vectors, image_vector, unit};
use super::labels::Labels;
use crate::pipeline::Tensor;

/// Why an answer of the engine cannot be told to a caller.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum MapFault {
    /// An output the result needs is not in the answer.
    #[error("the answer holds no output {0}")]
    Missing(&'static str),
    /// An output has another datatype.
    #[error("output {name} is not {wanted}")]
    Datatype {
        /// The output.
        name: &'static str,
        /// The datatype the result needs.
        wanted: &'static str,
    },
    /// An output has another shape, or other rows than the outputs beside it.
    #[error("output {name} has the shape {shape:?}")]
    Shape {
        /// The output.
        name: &'static str,
        /// Its shape.
        shape: Vec<i64>,
    },
    /// The model answered a class it has no name for.
    #[error("the model {model} has no name for class {class}")]
    ClassName {
        /// The model.
        model: String,
        /// The class number.
        class: i32,
    },
}

impl MapFault {
    /// What a caller is told: every one of these is a defect.
    pub const REASON: Reason = Reason::EngineFault;
}

/// A region a task was asked about, as the answer names it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Region {
    /// The box, normalized; `None` for the whole picture.
    pub area: Option<pb::Box>,
    /// Where the box came from.
    pub origin: Option<pb::BoxOrigin>,
}

/// The element types an output tensor is read as.
trait Element: Sized {
    const DATATYPE: &'static str;
    fn parts(tensor: &Tensor) -> Option<(&[i64], &[Self])>;
}

macro_rules! element {
    ($type:ty, $variant:ident, $datatype:literal) => {
        impl Element for $type {
            const DATATYPE: &'static str = $datatype;
            fn parts(tensor: &Tensor) -> Option<(&[i64], &[Self])> {
                match tensor {
                    Tensor::$variant { shape, data } => Some((shape.as_slice(), data.as_slice())),
                    _ => None,
                }
            }
        }
    };
}

element!(bool, Bool, "BOOL");
element!(i32, Int32, "INT32");
element!(i64, Int64, "INT64");
element!(f32, Fp32, "FP32");
element!(f64, Fp64, "FP64");

/// The answer of a photo whose status is `ok` (see [`photo_refusal`]).
#[derive(Debug, Clone, Copy)]
pub struct Answered<'a> {
    /// The picture's own size in pixels, width and height.
    pub size: (u32, u32),
    outputs: &'a [(String, Tensor)],
}

impl<'a> Answered<'a> {
    /// The answer that holds `outputs`.
    ///
    /// # Errors
    ///
    /// [`MapFault`] when it states no size of at least one pixel on a side.
    pub fn of(outputs: &'a [(String, Tensor)]) -> Result<Self, MapFault> {
        let mut answered = Self {
            size: (0, 0),
            outputs,
        };
        let [width, height] = answered.array::<i32, 2>("size")?;
        answered.size = match (u32::try_from(width), u32::try_from(height)) {
            (Ok(w), Ok(h)) if w > 0 && h > 0 => (w, h),
            _ => {
                return Err(MapFault::Shape {
                    name: "size",
                    shape: vec![i64::from(width), i64::from(height)],
                });
            }
        };
        Ok(answered)
    }

    fn tensor(&self, name: &'static str) -> Result<&'a Tensor, MapFault> {
        self.outputs
            .iter()
            .find(|(held, _)| held == name)
            .map(|(_, tensor)| tensor)
            .ok_or(MapFault::Missing(name))
    }

    /// The rows of the `[rows, 4]` boxes output `name`.
    ///
    /// # Errors
    ///
    /// [`MapFault`] for a missing or misshapen output.
    pub(super) fn count(&self, name: &'static str) -> Result<usize, MapFault> {
        self.rows::<f32, 4>(name).map(<[_]>::len)
    }

    fn parts<T: Element>(&self, name: &'static str) -> Result<(&'a [i64], &'a [T]), MapFault> {
        T::parts(self.tensor(name)?).ok_or(MapFault::Datatype {
            name,
            wanted: T::DATATYPE,
        })
    }

    /// A `[len]` output.
    fn list<T: Element>(&self, name: &'static str, len: usize) -> Result<&'a [T], MapFault> {
        let (shape, data) = self.parts::<T>(name)?;
        if shape == [len as i64] && data.len() == len {
            return Ok(data);
        }
        Err(MapFault::Shape {
            name,
            shape: shape.to_vec(),
        })
    }

    /// A `[N]` output.
    fn array<T: Element + Copy, const N: usize>(
        &self,
        name: &'static str,
    ) -> Result<[T; N], MapFault> {
        let data = self.list::<T>(name, N)?;
        <[T; N]>::try_from(data).map_err(|_| MapFault::Shape {
            name,
            shape: vec![data.len() as i64],
        })
    }

    /// A `[rows, width]` output: rows, width and values.
    fn table<T: Element>(&self, name: &'static str) -> Result<(usize, usize, &'a [T]), MapFault> {
        let (shape, data) = self.parts::<T>(name)?;
        if let &[rows, width] = shape
            && let (Ok(rows), Ok(width)) = (usize::try_from(rows), usize::try_from(width))
            && rows.checked_mul(width) == Some(data.len())
        {
            return Ok((rows, width, data));
        }
        Err(MapFault::Shape {
            name,
            shape: shape.to_vec(),
        })
    }

    /// A `[rows, W]` output; one with no row may state any width.
    fn rows<T: Element, const W: usize>(
        &self,
        name: &'static str,
    ) -> Result<&'a [[T; W]], MapFault> {
        let (rows, width, data) = self.table::<T>(name)?;
        if rows > 0 && width != W {
            return Err(MapFault::Shape {
                name,
                shape: vec![rows as i64, width as i64],
            });
        }
        Ok(data.as_chunks::<W>().0)
    }

    /// [`Answered::rows`] that must hold `count` rows.
    fn rows_of<T: Element, const W: usize>(
        &self,
        name: &'static str,
        count: usize,
    ) -> Result<&'a [[T; W]], MapFault> {
        let rows = self.rows::<T, W>(name)?;
        if rows.len() == count {
            return Ok(rows);
        }
        Err(MapFault::Shape {
            name,
            shape: vec![rows.len() as i64, W as i64],
        })
    }

    /// A BYTES output of `len` texts.
    fn texts(&self, name: &'static str, len: usize) -> Result<Vec<String>, MapFault> {
        let Tensor::Bytes(data) = self.tensor(name)? else {
            return Err(MapFault::Datatype {
                name,
                wanted: "BYTES",
            });
        };
        if data.len() != len {
            return Err(MapFault::Shape {
                name,
                shape: vec![data.len() as i64],
            });
        }
        Ok(data
            .iter()
            .map(|text| String::from_utf8_lossy(text).into_owned())
            .collect())
    }
}

fn named(labels: &Labels, class: i32) -> Result<&str, MapFault> {
    labels.name(class).ok_or_else(|| MapFault::ClassName {
        model: labels.model_ref().name,
        class,
    })
}

/// `v` pixels as a share of `of`, not clamped.
fn share(v: f64, of: u32) -> f32 {
    (v / f64::from(of)) as f32
}

fn point([x, y]: [f64; 2], (width, height): (u32, u32)) -> pb::Point {
    pb::Point {
        x: share(x, width),
        y: share(y, height),
    }
}

fn clamped_point(at: [f64; 2], size: (u32, u32)) -> pb::Point {
    let free = point(at, size);
    pb::Point {
        x: free.x.clamp(0.0, 1.0),
        y: free.y.clamp(0.0, 1.0),
    }
}

/// The normalized box of pixel corners `x1, y1, x2, y2`, clamped to the picture.
fn clamped_box([x1, y1, x2, y2]: [f64; 4], size: (u32, u32)) -> pb::Box {
    let (from, to) = (clamped_point([x1, y1], size), clamped_point([x2, y2], size));
    pb::Box {
        x1: from.x,
        y1: from.y,
        x2: to.x,
        y2: to.y,
    }
}

/// Best score first (ties keep the engine's order), at most `most`; true when rows were cut.
fn ranked<T>(rows: &mut Vec<T>, most: usize, score: impl Fn(&T) -> f32) -> bool {
    rows.sort_by(|a, b| score(b).total_cmp(&score(a)));
    let cut = rows.len() > most;
    rows.truncate(most);
    cut
}

/// An optional count of the request under its ceiling.
fn at_most(asked: Option<i32>, ceiling: usize) -> usize {
    asked
        .and_then(|n| usize::try_from(n).ok())
        .map_or(ceiling, |n| n.min(ceiling))
}
