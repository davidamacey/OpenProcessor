// Builds the DeepStream pipeline of the engine's config for main.cpp. The server and its tests
// only ever see the VideoPipeline interface; this is the one place that names the DeepStream one.
#pragma once

#include <memory>

#include "pipeline/engine.hpp"
#include "server/flags.hpp"

namespace op::video_engine {

enum class PipelineUse : std::uint8_t {
  kBuildEngines,  // created, never started: build_engines() only
  kServe,         // started when every engine is built; otherwise left stopped (Status says which)
};

// Renders the detectors' configs from the model manifest, checks every config and creates the
// pipeline. Throws std::runtime_error naming each defect (a defective nvinfer or tracker config, a
// manifest without the model, a pipeline that does not start).
[[nodiscard]] std::unique_ptr<VideoPipeline> make_pipeline(const StartOptions& options,
                                                           PipelineUse use);

}  // namespace op::video_engine
