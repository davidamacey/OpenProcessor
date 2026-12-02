#include "server/metrics.hpp"

#include <prometheus/client_metric.h>
#include <prometheus/metric_type.h>

#include <string>
#include <utility>

#include "core/events.hpp"

namespace op::video_engine {

namespace {

constexpr const char* kPrefix = "op_video_engine_";

prometheus::MetricFamily family(const std::string& name, const std::string& help,
                                prometheus::MetricType type) {
  prometheus::MetricFamily out;
  out.name = kPrefix + name;
  out.help = help;
  out.type = type;
  return out;
}

prometheus::MetricFamily counter(const std::string& name, const std::string& help, double value) {
  prometheus::MetricFamily out = family(name, help, prometheus::MetricType::Counter);
  prometheus::ClientMetric sample;
  sample.counter.value = value;
  out.metric.push_back(std::move(sample));
  return out;
}

}  // namespace

std::vector<prometheus::MetricFamily> metric_families(const PipelineStats& stats) {
  std::vector<prometheus::MetricFamily> out;
  out.push_back(counter("frames_decoded_total", "Frames decoded by NVDEC.",
                        static_cast<double>(stats.frames_decoded)));
  out.push_back(counter("frames_inferred_total", "Frames the detector ran on.",
                        static_cast<double>(stats.frames_inferred)));
  out.push_back(counter("stills_total", "JPEG stills handed to the client.",
                        static_cast<double>(stats.stills)));
  out.push_back(
      counter("decode_errors_total", "Decode errors.", static_cast<double>(stats.decode_errors)));
  out.push_back(counter("host_frame_bytes_total",
                        "Decoded frame bytes that reached host memory; 0 by construction.",
                        static_cast<double>(stats.host_frame_bytes)));
  out.push_back(
      counter("media_seconds_total", "Seconds of video media analysed.", stats.media_seconds));
  out.push_back(counter("windows_total", "Windows closed.", static_cast<double>(stats.windows)));

  prometheus::MetricFamily refusals =
      family("refusals_total", "Videos refused, by closed code.", prometheus::MetricType::Counter);
  for (int code = v1::RefusalCode_MIN; code <= v1::RefusalCode_MAX; ++code) {
    if (!v1::RefusalCode_IsValid(code) || code == v1::REFUSAL_CODE_UNSPECIFIED) {
      continue;
    }
    const auto refusal = static_cast<v1::RefusalCode>(code);
    const auto seen = stats.refusals.find(refusal);
    prometheus::ClientMetric sample;
    sample.label.push_back({"code", v1::RefusalCode_Name(refusal)});
    sample.counter.value = seen == stats.refusals.end() ? 0.0 : static_cast<double>(seen->second);
    refusals.metric.push_back(std::move(sample));
  }
  out.push_back(std::move(refusals));

  prometheus::MetricFamily busy =
      family("slots_busy", "Slots analysing a video now.", prometheus::MetricType::Gauge);
  prometheus::ClientMetric sample;
  sample.gauge.value = static_cast<double>(stats.slots_busy);
  busy.metric.push_back(std::move(sample));
  out.push_back(std::move(busy));
  return out;
}

MetricsEndpoint::MetricsEndpoint(const VideoPipeline& pipeline, const std::string& listen)
    : collectable_(std::make_shared<PipelineCollectable>(pipeline)), exposer_(listen) {
  exposer_.RegisterCollectable(collectable_);
}

}  // namespace op::video_engine
