// The engine's configs: the nvinfer configs rendered at start from the model manifest and the
// templates in configs/, and the start checks that refuse a defective nvinfer or tracker config
// by name, instead of a pipeline that starts and analyses nothing.
//
// nvinfer reads its config with GLib's GKeyFile (group [property]); this reads it with the same
// parser, so a file is judged exactly as the element will read it. Every rule below is one the
// nvinfer page states
// (https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvinfer.html) or one
// this engine relies on (its end-to-end parser, no clustering). Whether the model and engine files
// exist is not checked here: a missing engine is the normal first start (nvinfer builds it), and
// build_engines() reports the rest.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace op::video_engine {

// The facts of an nvinfer config the pipeline uses. Paths are absolute (nvinfer resolves a
// relative path against the config file's folder).
struct NvinferConfig {
  std::string path;
  int gie_id = 0;
  int process_mode = 1;  // 1 primary (full frame), 2 secondary (on objects of another detector)
  int operate_on_gie_id = -1;
  std::vector<int> operate_on_class_ids;
  int network_mode = 0;  // 0 fp32, 1 int8, 2 fp16
  int batch_size = 1;
  int interval = 0;
  int num_classes = 0;
  std::string onnx_file;
  std::string engine_file;
  std::string labels_file;
};

// The precision word of a network-mode ("fp32", "int8", "fp16").
std::string precision_of(int network_mode);

// Reads an nvinfer config; `defects` receives one sentence per defect, each naming the file.
NvinferConfig read_nvinfer_config(const std::string& path, std::vector<std::string>* defects);

// The labels file: one class name per line, in class-index order.
std::vector<std::string> read_labels(const std::string& path, std::vector<std::string>* defects);

// The tracker's maxShadowTrackingAge (TargetManagement), 0 with a defect when it is missing.
// A defect also when the engine's track expiry does not exceed it (core/track_state.hpp).
std::uint32_t read_tracker_shadow_age(const std::string& path, std::uint32_t expiry_frames,
                                      std::vector<std::string>* defects);

// The tracker capture needs the tracker to hand over its lists: `TargetManagement` must set
// `outputTerminatedTracks: 1` and `outputShadowTracks: 1` (Gst-nvtracker, "Miscellaneous Data
// Output"). One defect per missing key, naming the file.
void check_tracker_capture_outputs(const std::string& path, std::vector<std::string>* defects);

// -- rendering from the model manifest (pytorch_models/video/manifest.json, schema
// op-video-models-1, written by export/video_models.py) -----------------------------------------

inline constexpr const char* kManifestSchema = "op-video-models-1";

// One manifest entry. `input` holds nvinfer's own keys and their values as nvinfer writes them
// (a list joined with ';').
struct ManifestModel {
  std::string name;
  std::string role;       // objects, faces, reid
  std::string precision;  // fp32 (built FP16) or int8_qdq (explicitly quantised)
  std::string onnx;       // absolute
  std::string labels;     // absolute
  std::vector<std::pair<std::string, std::string>> input;
};

std::vector<ManifestModel> read_manifest(const std::string& path,
                                         std::vector<std::string>* defects);

// The entry for a role at the engine's precision word ("fp16" picks the fp32 graph, "int8" the
// int8_qdq graph); null with a defect when the manifest has none.
const ManifestModel* select_model(const std::vector<ManifestModel>& models, const std::string& role,
                                  const std::string& precision, std::vector<std::string>* defects);

// The engine's precision word of a manifest entry ("fp16" or "int8").
std::string engine_precision(const ManifestModel& model);

struct RenderRequest {
  std::string template_path;  // configs/<detector>.txt: the engine-side keys
  std::string out_path;       // the rendered config
  std::string engine_dir;     // writable: the ONNX link and the engine nvinfer builds beside it
  std::string parser_lib;     // libop_video_parsers.so
  int gpu_id = 0;
  std::uint32_t batch = 1;
  int interval = -1;  // -1 keeps the template's
  // Face path P: the object detector's class ids the face detector runs on ("person").
  std::vector<int> operate_on_class_ids;
};

// Writes the nvinfer config of `model`: the template's keys, the manifest's input keys, the
// model and labels paths, batch, GPU, network mode and the engine path nvinfer will build to.
// False with defects (naming the template) when it cannot.
bool render_model_config(const ManifestModel& model, const RenderRequest& request,
                         std::vector<std::string>* defects);

// Renders both detectors' configs for a start: objects.txt, and faces_secondary.txt (face path
// P, on the labels file's "person") or faces_primary.txt (face path F) when `face_path` is "P" or
// "F". The rendered files go to `engine_dir`.
struct EngineConfigRequest {
  std::string manifest;
  std::string configs_dir;
  std::string engine_dir;
  std::string parser_lib;
  std::string precision = "fp16";  // fp16 or int8, for both detectors
  std::string face_path;           // "", "P" or "F"
  int gpu_id = 0;
  std::uint32_t batch = 1;
  int interval = -1;
};

struct RenderedModel {
  std::string config;  // the rendered nvinfer config
  std::string name;    // the manifest's model name
  std::string precision;
};

struct RenderedConfigs {
  RenderedModel objects;
  RenderedModel faces;  // empty config without a face path
};

RenderedConfigs render_engine_configs(const EngineConfigRequest& request,
                                      std::vector<std::string>* defects);

}  // namespace op::video_engine
