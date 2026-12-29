//! Picture vectors. Every vector that leaves the engine has length 1, or no values at all when
//! there is nothing to compare: a zero row, or a row that holds NaN.

use op_vision_proto::v1beta1 as pb;

use super::{Answered, MapFault, Region};

/// `vector` at length 1; `None` when its length is zero or not a number.
pub fn unit(vector: &[f32]) -> Option<Vec<f32>> {
    let length = vector
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    (length.is_finite() && length > 0.0).then(|| {
        vector
            .iter()
            .map(|&v| (f64::from(v) / length) as f32)
            .collect()
    })
}

/// Per flag its unit vector, empty for a flag that is off or a row with no vector. `names` are the
/// `[flagged, dimension]` rows and the `[count]` flags.
pub(super) fn flagged_vectors(
    answered: &Answered<'_>,
    (rows_name, flags_name): (&'static str, &'static str),
    count: usize,
    dimension: i32,
) -> Result<Vec<Vec<f32>>, MapFault> {
    let flags = answered.list::<bool>(flags_name, count)?;
    let (rows, width, values) = answered.table::<f32>(rows_name)?;
    let flagged = flags.iter().filter(|&&on| on).count();
    if rows != flagged || (rows > 0 && i32::try_from(width).ok() != Some(dimension)) {
        return Err(MapFault::Shape {
            name: rows_name,
            shape: vec![rows as i64, width as i64],
        });
    }
    let mut rows = values.chunks_exact(width.max(1));
    Ok(flags
        .iter()
        .map(|&on| {
            on.then(|| rows.next())
                .flatten()
                .and_then(unit)
                .unwrap_or_default()
        })
        .collect())
}

/// The vector of the whole picture, in `space`.
///
/// # Errors
///
/// [`MapFault`] for a missing output or one that is not as wide as the space.
pub fn image_vector(
    answered: &Answered<'_>,
    space: pb::VectorSpace,
) -> Result<pb::EmbedImageResult, MapFault> {
    let width = usize::try_from(space.dimension).unwrap_or(0);
    let values = answered.list::<f32>("whole_embedding", width)?;
    Ok(pb::EmbedImageResult {
        space: Some(space),
        vector: Some(pb::Vector {
            values: unit(values).unwrap_or_default(),
        }),
    })
}

/// One vector per box of `regions`, in `space`; `truncated` says boxes were left out before.
///
/// # Errors
///
/// [`MapFault`] for a missing or misshapen output, or an answer for another number of boxes.
pub fn box_vectors(
    answered: &Answered<'_>,
    space: pb::VectorSpace,
    regions: &[Region],
    truncated: bool,
) -> Result<pb::EmbedBoxesResult, MapFault> {
    let vectors = flagged_vectors(
        answered,
        ("crop_embeddings", "crop_embedded"),
        regions.len(),
        space.dimension,
    )?;
    Ok(pb::EmbedBoxesResult {
        space: Some(space),
        vectors: regions
            .iter()
            .zip(vectors)
            .map(|(region, values)| pb::BoxVector {
                r#box: region.area,
                embedded: !values.is_empty(),
                vector: Some(pb::Vector { values }),
                origin: region.origin,
            })
            .collect(),
        truncated,
    })
}
