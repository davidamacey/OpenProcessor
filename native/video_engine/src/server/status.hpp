// What EngineStatus says: slot counts from admission, models and card from the pipeline.
#pragma once

#include "core/events.hpp"
#include "pipeline/engine.hpp"
#include "server/admission.hpp"

namespace op::video_engine {

// Ready means: not draining, at least one model, every engine built, the GStreamer registry
// complete. `not_ready_reason` names the first thing that is not so, the missing models by name.
[[nodiscard]] v1::EngineStatus build_engine_status(const EngineFacts& facts,
                                                   const AdmissionSnapshot& admission,
                                                   bool draining);

}  // namespace op::video_engine
