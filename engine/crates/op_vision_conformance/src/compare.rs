//! The one comparison of two answers. Names, counts, order, states and reasons must be equal.
//! Floats are compared with a tolerance, because a real engine puts a photo in a different batch
//! each time, at half precision. The two figures are starting values, not measured: the engine's
//! own repeat runs set them.

use prost_reflect::{DynamicMessage, ReflectMessage, Value};

/// How far two coordinates or scores may be apart.
pub(crate) const TOLERANCE: f32 = 2e-3;
/// The least cosine of two vectors that are the same.
const SAME_VECTOR: f32 = 0.999;

pub(crate) fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(a, b)| a * b).sum();
    let length = |v: &[f32]| v.iter().map(|v| v * v).sum::<f32>().sqrt();
    dot / (length(a) * length(b)).max(f32::MIN_POSITIVE)
}

/// The values of a list field of numbers.
pub(crate) fn floats(message: &DynamicMessage, field: &str) -> Vec<f32> {
    message
        .get_field_by_name(field)
        .and_then(|value| {
            value
                .as_list()
                .map(|items| items.iter().filter_map(Value::as_f32).collect())
        })
        .unwrap_or_default()
}

fn vectors(a: &DynamicMessage, b: &DynamicMessage) -> bool {
    let (a, b) = (floats(a, "values"), floats(b, "values"));
    a.len() == b.len() && (a.is_empty() || cosine(&a, &b) >= SAME_VECTOR)
}

fn values(a: &Value, b: &Value, ignore: &[&str]) -> Result<(), String> {
    match (a, b) {
        (Value::F32(a), Value::F32(b)) if (a - b).abs() <= TOLERANCE => Ok(()),
        (Value::F32(a), Value::F32(b)) => Err(format!(": {a} and {b}")),
        (Value::Message(a), Value::Message(b)) => equal(a, b, ignore),
        (Value::List(a), Value::List(b)) => {
            if a.len() != b.len() {
                return Err(format!(": {} and {} items", a.len(), b.len()));
            }
            a.iter().zip(b).enumerate().try_for_each(|(i, (a, b))| {
                values(a, b, ignore).map_err(|why| format!("[{i}]{why}"))
            })
        }
        (a, b) if a == b => Ok(()),
        (a, b) => Err(format!(": {a:?} and {b:?}")),
    }
}

/// Holds that two messages of one type say the same, the fields named in `ignore` apart.
///
/// The error is the path of the first difference and the two values.
pub(crate) fn equal(a: &DynamicMessage, b: &DynamicMessage, ignore: &[&str]) -> Result<(), String> {
    let descriptor = a.descriptor();
    if descriptor.name() == "Vector" {
        return if vectors(a, b) {
            Ok(())
        } else {
            Err(": the vectors differ".to_owned())
        };
    }
    for field in descriptor.fields() {
        if ignore.contains(&field.name()) {
            continue;
        }
        if field.supports_presence() && a.has_field(&field) != b.has_field(&field) {
            return Err(format!(".{}: set in one answer only", field.name()));
        }
        values(&a.get_field(&field), &b.get_field(&field), ignore)
            .map_err(|why| format!(".{}{why}", field.name()))?;
    }
    Ok(())
}
