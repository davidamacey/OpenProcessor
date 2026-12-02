#include "server/status.hpp"

#include <string>

namespace op::video_engine {

namespace {

std::string not_ready_reason(const EngineFacts& facts, bool draining) {
  if (draining) {
    return "draining: the engine is shutting down";
  }
  if (facts.models.empty()) {
    return "no model in the engine config";
  }
  std::string missing;
  for (const ModelFacts& model : facts.models) {
    if (!model.engine_built) {
      missing += (missing.empty() ? "" : ", ") + model.name;
    }
  }
  if (!missing.empty()) {
    return "engine not built: " + missing;
  }
  if (!facts.registry_ok) {
    return "the GStreamer registry lacks an element of the chain";
  }
  return {};
}

}  // namespace

v1::EngineStatus build_engine_status(const EngineFacts& facts, const AdmissionSnapshot& admission,
                                     bool draining) {
  v1::EngineStatus status;
  const std::string reason = not_ready_reason(facts, draining);
  status.set_ready(reason.empty());
  status.set_not_ready_reason(reason);
  status.set_slots_total(admission.slots);
  status.set_slots_free(admission.slots - admission.running);
  status.set_fresh_slots(admission.fresh_slots);
  status.set_waiting(admission.waiting);
  for (const ModelFacts& model : facts.models) {
    v1::ModelStatus* out = status.add_models();
    out->set_name(model.name);
    out->set_precision(model.precision);
    out->set_engine_built(model.engine_built);
  }
  status.set_gpu_name(facts.gpu_name);
  status.set_gpu_uuid(facts.gpu_uuid);
  status.set_registry_ok(facts.registry_ok);
  return status;
}

}  // namespace op::video_engine
