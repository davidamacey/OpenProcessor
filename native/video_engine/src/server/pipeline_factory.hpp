// The one place `main.cpp` needs the DeepStream pipeline from. Declared here, defined by
// pipeline/ (lane L-VE1a); the server and its tests only ever see the VideoPipeline interface.
#pragma once

#include <memory>

#include "pipeline/engine.hpp"
#include "server/flags.hpp"

namespace op::video_engine {

// Builds the DeepStream pipeline of the config. Throws std::runtime_error naming what is wrong
// (an unreadable or defective nvinfer config, a missing model file, no GPU).
[[nodiscard]] std::unique_ptr<VideoPipeline> make_pipeline(const PipelineOptions& options);

}  // namespace op::video_engine
