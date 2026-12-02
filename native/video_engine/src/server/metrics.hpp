// The engine's Prometheus series (op_video_engine_*), read from the pipeline at each scrape.
// prometheus-cpp 1.0.2 (Ubuntu 24.04 `prometheus-cpp-dev`): an Exposer serves /metrics from a
// Collectable; this one builds its families from VideoPipeline::stats() when asked, so the numbers
// are the pipeline's own totals and nothing is copied or counted twice.
// https://github.com/jupp0r/prometheus-cpp (README: Exposer, RegisterCollectable)
#pragma once

#include <prometheus/collectable.h>
#include <prometheus/exposer.h>
#include <prometheus/metric_family.h>

#include <memory>
#include <string>
#include <vector>

#include "pipeline/engine.hpp"

namespace op::video_engine {

// The families for one reading of the pipeline's totals: counters frames_decoded, frames_inferred,
// stills, decode_errors, host_frame_bytes, media_seconds, windows, refusals{code} (every code of
// the contract, zero included) and the gauge slots_busy, each named op_video_engine_<name>[_total].
[[nodiscard]] std::vector<prometheus::MetricFamily> metric_families(const PipelineStats& stats);

class PipelineCollectable final : public prometheus::Collectable {
 public:
  explicit PipelineCollectable(const VideoPipeline& pipeline) : pipeline_(pipeline) {}
  [[nodiscard]] std::vector<prometheus::MetricFamily> Collect() const override {
    return metric_families(pipeline_.stats());
  }

 private:
  const VideoPipeline& pipeline_;
};

// Serves /metrics on `listen` ("host:port") for as long as it lives. Throws when the port is taken.
class MetricsEndpoint {
 public:
  MetricsEndpoint(const VideoPipeline& pipeline, const std::string& listen);

 private:
  std::shared_ptr<PipelineCollectable> collectable_;
  prometheus::Exposer exposer_;
};

}  // namespace op::video_engine
