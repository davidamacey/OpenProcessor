// Start checks of the nvinfer and tracker configs: the engine refuses to start on a defective
// config and names it, instead of a pipeline that starts and analyses nothing.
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

}  // namespace op::video_engine
