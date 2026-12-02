#include "pipeline/config_check.hpp"

#include <glib.h>
#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <fstream>
#include <memory>

#include "core/track_state.hpp"

namespace op::video_engine {

namespace {

constexpr const char* kGroup = "property";
constexpr const char* kParser = "NvDsInferParseOpEnd2End";
constexpr int kClusterNone = 4;

std::string name_of(const std::string& path) {
  return std::filesystem::path(path).filename().string();
}

struct KeyFile {
  std::unique_ptr<GKeyFile, decltype(&g_key_file_free)> file{g_key_file_new(), g_key_file_free};

  [[nodiscard]] bool has(const char* key) const {
    return g_key_file_has_key(file.get(), kGroup, key, nullptr) != FALSE;
  }
  [[nodiscard]] std::string str(const char* key) const {
    gchar* v = g_key_file_get_string(file.get(), kGroup, key, nullptr);
    std::string out = v != nullptr ? v : "";
    g_free(v);
    return out;
  }
  // false when the key is present but not an integer
  bool integer(const char* key, int* out) const {
    if (!has(key)) {
      return true;
    }
    GError* err = nullptr;
    const gint v = g_key_file_get_integer(file.get(), kGroup, key, &err);
    if (err != nullptr) {
      g_error_free(err);
      return false;
    }
    *out = v;
    return true;
  }
  bool integers(const char* key, std::vector<int>* out) const {
    if (!has(key)) {
      return true;
    }
    gsize n = 0;
    GError* err = nullptr;
    gint* v = g_key_file_get_integer_list(file.get(), kGroup, key, &n, &err);
    if (err != nullptr) {
      g_error_free(err);
      return false;
    }
    out->assign(v, v + n);
    g_free(v);
    return true;
  }
};

std::string resolve(const std::string& config_path, const std::string& value) {
  if (value.empty()) {
    return value;
  }
  const std::filesystem::path p(value);
  if (p.is_absolute()) {
    return value;
  }
  return (std::filesystem::path(config_path).parent_path() / p).lexically_normal().string();
}

}  // namespace

std::string precision_of(int network_mode) {
  switch (network_mode) {
    case 1:
      return "int8";
    case 2:
      return "fp16";
    default:
      return "fp32";
  }
}

NvinferConfig read_nvinfer_config(const std::string& path, std::vector<std::string>* defects) {
  NvinferConfig c;
  c.path = path;
  const std::string name = name_of(path);
  const auto defect = [&](const std::string& what) { defects->push_back(name + ": " + what); };

  KeyFile kf;
  GError* err = nullptr;
  if (g_key_file_load_from_file(kf.file.get(), path.c_str(), G_KEY_FILE_NONE, &err) == FALSE) {
    defect(std::string("cannot be read as a key file (") + (err != nullptr ? err->message : "") +
           ")");
    if (err != nullptr) {
      g_error_free(err);
    }
    return c;
  }
  if (g_key_file_has_group(kf.file.get(), kGroup) == FALSE) {
    defect("has no [property] group; nvinfer refuses to start without it");
    return c;
  }

  const auto int_key = [&](const char* key, int* out) {
    if (!kf.integer(key, out)) {
      defect(std::string(key) + " is not an integer");
    }
  };
  int_key("gie-unique-id", &c.gie_id);
  int_key("process-mode", &c.process_mode);
  int_key("operate-on-gie-id", &c.operate_on_gie_id);
  int_key("network-mode", &c.network_mode);
  int_key("batch-size", &c.batch_size);
  int_key("interval", &c.interval);
  int_key("num-detected-classes", &c.num_classes);
  if (!kf.integers("operate-on-class-ids", &c.operate_on_class_ids)) {
    defect("operate-on-class-ids is not a list of integers");
  }

  std::vector<int> dims;
  if (!kf.integers("infer-dims", &dims) ||
      (kf.has("infer-dims") &&
       (dims.size() != 3 || std::any_of(dims.begin(), dims.end(), [](int d) { return d <= 0; })))) {
    defect("infer-dims=" + kf.str("infer-dims") + " is not three positive integers (c;h;w)");
  }
  int input_order = 0;
  int_key("network-input-order", &input_order);
  if (input_order != 0 && !kf.has("infer-dims")) {
    defect(
        "network-input-order is not NCHW and infer-dims is missing; nvinfer reads the input as "
        "CHW without it");
  }

  c.onnx_file = resolve(path, kf.str("onnx-file"));
  c.engine_file = resolve(path, kf.str("model-engine-file"));
  c.labels_file = resolve(path, kf.str("labelfile-path"));
  if (c.onnx_file.empty() && c.engine_file.empty()) {
    defect("names neither onnx-file nor model-engine-file");
  }
  if (c.gie_id < 1) {
    defect("gie-unique-id is missing or below 1");
  }
  if (c.batch_size < 1) {
    defect("batch-size is below 1");
  }
  if (c.num_classes < 1) {
    defect("num-detected-classes is missing or below 1");
  }
  int network_type = 0;
  int_key("network-type", &network_type);
  if (network_type != 0) {
    defect("network-type is not 0 (detector)");
  }
  int cluster_mode = -1;
  int_key("cluster-mode", &cluster_mode);
  if (cluster_mode != kClusterNone) {
    defect("cluster-mode is not 4: the end-to-end graph already kept one box per object");
  }
  if (kf.str("parse-bbox-func-name") != kParser || kf.str("custom-lib-path").empty()) {
    defect(std::string("does not name the engine's box parser (parse-bbox-func-name=") + kParser +
           " and custom-lib-path)");
  }
  if (c.process_mode != 1 && c.process_mode != 2) {
    defect("process-mode is neither 1 (primary) nor 2 (secondary)");
  }
  if (c.process_mode == 2 && c.operate_on_gie_id < 1) {
    defect("process-mode=2 without operate-on-gie-id: a secondary detector needs its parent");
  }
  return c;
}

std::vector<std::string> read_labels(const std::string& path, std::vector<std::string>* defects) {
  std::vector<std::string> labels;
  std::ifstream in(path);
  if (!in) {
    defects->push_back(name_of(path) + ": the labels file cannot be read");
    return labels;
  }
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    labels.push_back(line);
  }
  if (labels.empty()) {
    defects->push_back(name_of(path) + ": the labels file is empty");
  }
  return labels;
}

std::uint32_t read_tracker_shadow_age(const std::string& path, std::uint32_t expiry_frames,
                                      std::vector<std::string>* defects) {
  const std::string name = name_of(path);
  YAML::Node root;
  try {
    root = YAML::LoadFile(path);
  } catch (const YAML::Exception& e) {
    defects->push_back(name + ": cannot be read as YAML (" + e.what() + ")");
    return 0;
  }
  const YAML::Node age = root["TargetManagement"]["maxShadowTrackingAge"];
  if (!age || !age.IsScalar()) {
    defects->push_back(name + ": TargetManagement.maxShadowTrackingAge is missing");
    return 0;
  }
  std::uint32_t value = 0;
  try {
    value = age.as<std::uint32_t>();
  } catch (const YAML::Exception&) {
    defects->push_back(name + ": maxShadowTrackingAge is not a whole number");
    return 0;
  }
  if (!expiry_exceeds_shadow_age(expiry_frames, value)) {
    defects->push_back(name + ": maxShadowTrackingAge " + std::to_string(value) +
                       " is not below the engine's track expiry of " +
                       std::to_string(expiry_frames) +
                       " frames; a target in shadow tracking would be ended and split in two");
  }
  return value;
}

}  // namespace op::video_engine
