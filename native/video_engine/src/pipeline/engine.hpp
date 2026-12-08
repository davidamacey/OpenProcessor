// The engine as the server sees it: K slots that each analyse one video at a time.
//
// The DeepStream implementation is pipeline/pipeline.hpp; the server's tests implement this
// interface with a fake, so nothing here names a DeepStream or GStreamer type.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/events.hpp"

namespace op::video_engine {

// One video to analyse: the request as the client sent it.
struct SlotJob {
  v1::AnalyseRequest request;
};

enum class SubmitResult : std::uint8_t {
  kStarted,     // a slot took the job; events follow on the sink
  kNoFreeSlot,  // every slot is busy; admission should have waited
  kDuplicate,   // a job with this video_ref is already running
  kNotReady,    // the pipeline is not running (engines missing, start failed, draining)
};

// One model of the running config.
struct ModelFacts {
  std::string name;
  std::string precision;  // "fp16" or "int8"
  bool engine_built = false;
};

// What EngineStatus reports beside the slot counts.
struct EngineFacts {
  std::vector<ModelFacts> models;
  bool registry_ok = false;  // the GStreamer registry holds every element of the chain
  std::string gpu_name;
  std::string gpu_uuid;
};

// Totals since start, for the metrics endpoint (series op_video_engine_*).
struct PipelineStats {
  std::uint32_t slots_total = 0;
  std::uint32_t slots_busy = 0;
  std::uint64_t frames_decoded = 0;
  std::uint64_t frames_inferred = 0;
  std::uint64_t stills = 0;
  std::uint64_t decode_errors = 0;
  std::uint64_t host_frame_bytes = 0;
  double media_seconds = 0.0;
  std::uint64_t windows = 0;
  std::map<v1::RefusalCode, std::uint64_t> refusals;
};

// The result of building every missing TensorRT engine of the config.
struct BuildReport {
  bool ok = false;
  std::vector<std::string> built;   // model names built by this call
  std::vector<std::string> failed;  // "<model>: <reason>"
};

class VideoPipeline {
 public:
  VideoPipeline() = default;
  VideoPipeline(const VideoPipeline&) = delete;
  VideoPipeline& operator=(const VideoPipeline&) = delete;
  VideoPipeline(VideoPipeline&&) = delete;
  VideoPipeline& operator=(VideoPipeline&&) = delete;
  virtual ~VideoPipeline() = default;

  // Starts `job` on a free slot. On kStarted the sink receives the video's events until its
  // terminal event (a refusal or the window with `done`) or until cancel(); `sink` must outlive
  // that. Never blocks on decoding.
  virtual SubmitResult submit(SlotJob job, EventSink& sink) = 0;

  // Stops the video and frees its slot. Returns false when no job has this video_ref. When it
  // returns true, the sink of that job receives no further call.
  virtual bool cancel(const std::string& video_ref) = 0;

  // The sink delivered one window end of `video_ref` to its client. A slot holding more than two
  // undelivered windows stops decoding until this call drains it; other slots keep batching.
  virtual void window_delivered(const std::string& video_ref) = 0;

  [[nodiscard]] virtual PipelineStats stats() const = 0;

  // Builds every missing TensorRT engine of the config and returns; serves nothing.
  virtual BuildReport build_engines() = 0;

  [[nodiscard]] virtual EngineFacts facts() const = 0;
};

}  // namespace op::video_engine
