//! The `ModelStatistics` subset (plan 6.4): what the runtime's own series count per model, in the
//! shape of the KServe v2 statistics extension
//! (<https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_statistics.md>).
//! The counts are those of `op_frame_engine_model_*` (plan 6.5); one source, two readers.
//!
//! Filled: `inference_count`, `execution_count`, `last_inference`, and the `queue` and
//! `compute_infer` durations of `inference_stats`, each with its count. Everything else (batch
//! statistics, `memory_usage`, the cache and per-phase timings the runtime does not separate) stays
//! unset.
//!
//! `last_inference` (the extension's field, milliseconds since the epoch) is read our way here: the
//! last answered call, or the load when none was answered since, so that a model just loaded never
//! looks idle. A model never loaded reports 0.

use crate::models::metrics::{ByModel, ModelMetrics};
use crate::proto::{InferStatistics, ModelStatistics, StatisticDuration};

/// The statistics of `model` at `version`.
#[must_use]
pub fn of(metrics: &ModelMetrics, model: &str, version: &str) -> ModelStatistics {
    let label = ByModel {
        model: model.to_owned(),
    };
    let inferences = metrics.inference_count.get(&label).map_or(0, |c| c.get());
    let executions = metrics.exec_count.get(&label).map_or(0, |c| c.get());
    let queue_ns = nanos(metrics.queue_seconds.get(&label).map_or(0.0, |c| c.get()));
    let compute_ns = nanos(metrics.compute_seconds.get(&label).map_or(0.0, |c| c.get()));
    ModelStatistics {
        name: model.to_owned(),
        version: version.to_owned(),
        inference_count: inferences,
        execution_count: executions,
        last_inference: metrics.last_used_ms(model),
        inference_stats: Some(InferStatistics {
            queue: Some(StatisticDuration {
                count: inferences,
                ns: queue_ns,
            }),
            compute_infer: Some(StatisticDuration {
                count: executions,
                ns: compute_ns,
            }),
            ..InferStatistics::default()
        }),
        ..ModelStatistics::default()
    }
}

/// Seconds as whole nanoseconds, saturating.
fn nanos(seconds: f64) -> u64 {
    // `as` saturates a float cast to an integer: negative and NaN become 0, a huge value u64::MAX.
    (seconds * 1e9) as u64
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use super::*;

    fn at(ms: u64) -> SystemTime {
        UNIX_EPOCH + Duration::from_millis(ms)
    }

    #[test]
    fn last_inference_is_the_last_use_the_load_until_a_call_is_answered() {
        let metrics = ModelMetrics::default();
        // the load, no call answered yet
        metrics.used("m", at(1_000));
        assert_eq!(of(&metrics, "m", "1").last_inference, 1_000);
        // a call answered later
        metrics.used("m", at(2_500));
        assert_eq!(of(&metrics, "m", "1").last_inference, 2_500);
        assert_eq!(of(&metrics, "other", "1").last_inference, 0);
    }

    #[test]
    fn the_counts_of_the_series_are_the_statistics() {
        let metrics = ModelMetrics::default();
        let label = ByModel {
            model: "m".to_owned(),
        };
        metrics.inference_count.get_or_create(&label).inc_by(7);
        metrics.exec_count.get_or_create(&label).inc_by(3);
        metrics.queue_seconds.get_or_create(&label).inc_by(0.5);
        metrics.compute_seconds.get_or_create(&label).inc_by(1.25);

        let s = of(&metrics, "m", "1");
        assert_eq!((s.name.as_str(), s.version.as_str()), ("m", "1"));
        assert_eq!((s.inference_count, s.execution_count), (7, 3));
        let stats = s.inference_stats.expect("inference stats");
        assert_eq!(
            stats.queue,
            Some(StatisticDuration {
                count: 7,
                ns: 500_000_000
            })
        );
        assert_eq!(
            stats.compute_infer,
            Some(StatisticDuration {
                count: 3,
                ns: 1_250_000_000
            })
        );
    }

    #[test]
    fn a_model_never_called_reports_zeros_and_creates_no_series() {
        let metrics = ModelMetrics::default();
        let s = of(&metrics, "idle", "1");
        assert_eq!((s.inference_count, s.execution_count), (0, 0));
        assert_eq!(s.last_inference, 0, "never loaded");
        assert!(
            metrics
                .inference_count
                .get(&ByModel {
                    model: "idle".into()
                })
                .is_none()
        );
    }
}
