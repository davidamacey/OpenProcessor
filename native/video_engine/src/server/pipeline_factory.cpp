#include "server/pipeline_factory.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "pipeline/config_check.hpp"
#include "pipeline/pipeline.hpp"

namespace op::video_engine {

namespace {

std::string joined(const std::vector<std::string>& defects) {
  std::string out;
  for (const std::string& defect : defects) {
    out += (out.empty() ? "" : "; ") + defect;
  }
  return out;
}

}  // namespace

std::unique_ptr<VideoPipeline> make_pipeline(const StartOptions& options, PipelineUse use) {
  std::vector<std::string> defects;
  EngineConfigRequest render;
  render.manifest = options.models_dir + "/manifest.json";
  render.configs_dir = options.config_dir;
  render.engine_dir = options.engine_dir;
  render.parser_lib = options.parser_lib;
  render.precision = options.detector_precision;
  render.face_path = options.face_path == "none" ? "" : options.face_path;
  render.batch = options.slots;
  const RenderedConfigs rendered = render_engine_configs(render, &defects);
  if (!defects.empty()) {
    throw std::runtime_error("engine configs: " + joined(defects));
  }

  PipelineOptions pipeline;
  pipeline.slots = options.slots;
  pipeline.mux_config = options.config_dir + "/mux.txt";
  pipeline.tracker_config = options.config_dir + "/tracker_nvdcf_perf.yml";
  pipeline.objects_config = rendered.objects.config;
  pipeline.faces_config = rendered.faces.config;
  pipeline.models = {rendered.objects};
  if (!rendered.faces.config.empty()) {
    pipeline.models.push_back(rendered.faces);
  }
  if (options.face_path == "P") {
    pipeline.face_path = FacePath::kSecondary;
  } else if (options.face_path == "F") {
    pipeline.face_path = FacePath::kPrimary;
  }
  std::unique_ptr<DeepStreamPipeline> created = DeepStreamPipeline::create(pipeline, &defects);
  if (!created) {
    throw std::runtime_error("pipeline configs: " + joined(defects));
  }
  if (use == PipelineUse::kServe) {
    bool all_built = true;
    for (const ModelFacts& model : created->facts().models) {
      all_built = all_built && model.engine_built;
    }
    std::string error;
    if (all_built && !created->start(&error)) {
      throw std::runtime_error("the pipeline did not start: " + error);
    }
  }
  return created;
}

}  // namespace op::video_engine
