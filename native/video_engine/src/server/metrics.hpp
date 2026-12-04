// The engine's Prometheus series (op_video_engine_*), read from the pipeline at each scrape.
// prometheus-cpp 1.0.2 (Ubuntu 24.04 `prometheus-cpp-dev`): an Exposer serves /metrics from a
// Collectable; this one builds its families from VideoPipeline::stats() when asked, so the numbers
// are the pipeline's own totals and nothing is copied or counted twice.
// https://github.com/jupp0r/prometheus-cpp (README: Exposer, RegisterCollectable)
#pragma once

#include <prometheus/collectable.h>
#include <prometheus/exposer.h>
#include <prometheus/metric_family.h>

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pipeline/engine.hpp"
#include "server/service.hpp"

namespace op::video_engine {

// The families for one reading of the pipeline's totals: counters frames_decoded, frames_inferred,
// stills, decode_errors, host_frame_bytes, media_seconds, windows, refusals{code} (every code of
// the contract, zero included), the gauges slots_busy (the pipeline's slots) and slots_held (the
// service's admitted calls; a value that stays above slots_busy with the GPU idle is a leak) and
// the counter idle_releases (calls cancelled for lack of client progress), each named
// op_video_engine_<name>[_total].
[[nodiscard]] std::vector<prometheus::MetricFamily> metric_families(const PipelineStats& stats,
                                                                    const ServiceCounts& counts);

using ServiceCountsSource = std::function<ServiceCounts()>;

class PipelineCollectable final : public prometheus::Collectable {
 public:
  PipelineCollectable(const VideoPipeline& pipeline, ServiceCountsSource counts)
      : pipeline_(pipeline), counts_(std::move(counts)) {}
  [[nodiscard]] std::vector<prometheus::MetricFamily> Collect() const override {
    return metric_families(pipeline_.stats(), counts_());
  }

 private:
  const VideoPipeline& pipeline_;
  ServiceCountsSource counts_;
};

// Serves /metrics on `listen` ("host:port") for as long as it lives. Throws when the port is taken.
class MetricsEndpoint {
 public:
  MetricsEndpoint(const VideoPipeline& pipeline, ServiceCountsSource counts,
                  const std::string& listen);

 private:
  std::shared_ptr<PipelineCollectable> collectable_;
  prometheus::Exposer exposer_;
};

}  // namespace op::video_engine
