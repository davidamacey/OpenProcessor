//! The series of the accuracy warning (see [`super::accuracy`]): for each loaded model the measured ratio of
//! what it was placed on against FP32, shown once the load is done and removed when the model unloads, as the
//! executor gauge is.
//!
//! - `op_frame_engine_model_accuracy_ratio{model, executor, precision, metric, card, dataset}`: the ratio, `-1`
//!   with `metric="none"` and empty `card` and `dataset` for a placement with no measurement.
//! - `..._accuracy_delta_points`, `..._accuracy_warning` (1 below the 99 % bar) with the same labels.
//! - `..._accuracy_info{..., measured_on}`: 1, the entry's metadata (the Prometheus "info metric" pattern,
//!   <https://prometheus.io/docs/practices/naming/>).
//!
//! `card` and `dataset` take values from the rows of the compiled-in evidence file only, never from a request or
//! the running card, so each set is as large as that committed file: the card models and data sets something was
//! measured on. Two rows of one model and metric differ in them, so without the labels one would hide the other.

use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, PoisonError};

use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::registry::Registry;

use super::accuracy::Reading;

type Real = Gauge<f64, AtomicU64>;

/// Labels of the ratio, delta and warning series.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByAccuracy {
    /// The model's repository name.
    pub model: String,
    /// `rust` or `tensorrt`.
    pub executor: String,
    /// The placed precision.
    pub precision: String,
    /// The metric, one of a bounded set, or `none`.
    pub metric: String,
    /// The card model it was measured on, empty when not measured.
    pub card: String,
    /// The set it was measured on, empty when not measured.
    pub dataset: String,
}

/// Labels of the info series.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct AccuracyInfo {
    /// The model's repository name.
    pub model: String,
    /// `rust` or `tensorrt`.
    pub executor: String,
    /// The placed precision.
    pub precision: String,
    /// The metric, or `none`.
    pub metric: String,
    /// The card model it was measured on.
    pub card: String,
    /// The set it was measured on.
    pub dataset: String,
    /// The day.
    pub measured_on: String,
}

type Shown = Vec<(ByAccuracy, AccuracyInfo)>;

#[derive(Debug, Default)]
struct State {
    loading: HashMap<String, Vec<(String, Reading)>>,
    shown: HashMap<String, Shown>,
}

/// The accuracy series of every model.
#[derive(Debug, Clone, Default)]
pub struct AccuracyMetrics {
    ratio: Family<ByAccuracy, Real>,
    delta_points: Family<ByAccuracy, Real>,
    warning: Family<ByAccuracy, Real>,
    info: Family<AccuracyInfo, Real>,
    state: Arc<Mutex<State>>,
}

impl AccuracyMetrics {
    /// `model` is loading with these readings: the series show once the load is done.
    pub fn chosen(&self, model: &str, readings: &[Reading]) {
        let held = readings
            .iter()
            .map(|r| (model.to_owned(), r.clone()))
            .collect();
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .loading
            .insert(model.to_owned(), held);
    }

    /// `model` was made ready (`loaded`) or unloaded: its series are shown or removed.
    pub fn loaded(&self, model: &str, loaded: bool) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        for (by, info) in state.shown.remove(model).unwrap_or_default() {
            self.ratio.remove(&by);
            self.delta_points.remove(&by);
            self.warning.remove(&by);
            self.info.remove(&info);
        }
        let Some(held) = state.loading.remove(model).filter(|_| loaded) else {
            return;
        };
        let mut shown = Vec::new();
        for (name, r) in held {
            let by = ByAccuracy {
                model: name.clone(),
                executor: r.executor.to_owned(),
                precision: r.precision.to_owned(),
                metric: r.metric.to_owned(),
                card: r.card,
                dataset: r.dataset,
            };
            let info = AccuracyInfo {
                model: name,
                executor: by.executor.clone(),
                precision: by.precision.clone(),
                metric: by.metric.clone(),
                card: by.card.clone(),
                dataset: by.dataset.clone(),
                measured_on: r.measured_on,
            };
            self.ratio.get_or_create(&by).set(r.ratio);
            self.delta_points.get_or_create(&by).set(r.delta_points);
            self.warning
                .get_or_create(&by)
                .set(f64::from(u8::from(r.warning)));
            self.info.get_or_create(&info).set(1.0);
            shown.push((by, info));
        }
        state.shown.insert(model.to_owned(), shown);
    }

    /// Register the series with `registry`.
    pub(crate) fn register(&self, registry: &mut Registry) {
        registry.register(
            "op_frame_engine_model_accuracy_ratio",
            "Share of the same executor's FP32 score the placed precision keeps, by model, executor, precision, metric, card and data set; -1 with metric none when it was not measured",
            self.ratio.clone(),
        );
        registry.register(
            "op_frame_engine_model_accuracy_delta_points",
            "Served minus FP32 score in points (negative is a loss), by model, executor, precision, metric, card and data set",
            self.delta_points.clone(),
        );
        registry.register(
            "op_frame_engine_model_accuracy_warning",
            "1 when the placed precision keeps less than 99% of FP32's score on the metric",
            self.warning.clone(),
        );
        registry.register(
            "op_frame_engine_model_accuracy_info",
            "1 for each accuracy measurement shown, with the day it was measured",
            self.info.clone(),
        );
    }
}

#[cfg(test)]
mod tests;
