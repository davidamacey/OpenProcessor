#include "pipeline/config_check.hpp"

#include <glib.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>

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

void check_tracker_capture_outputs(const std::string& path, std::vector<std::string>* defects) {
  const std::string name = name_of(path);
  YAML::Node root;
  try {
    root = YAML::LoadFile(path);
  } catch (const YAML::Exception& e) {
    defects->push_back(name + ": cannot be read as YAML (" + e.what() + ")");
    return;
  }
  for (const char* key : {"outputTerminatedTracks", "outputShadowTracks"}) {
    const YAML::Node node = root["TargetManagement"][key];
    bool on = false;
    try {
      on = node && node.as<int>() == 1;
    } catch (const YAML::Exception&) {
      on = false;
    }
    if (!on) {
      defects->push_back(name + ": the tracker capture needs TargetManagement." + key + ": 1");
    }
  }
}

// -- rendering ------------------------------------------------------------------------------------

namespace {

constexpr int kNetworkModeFp32 = 0;
constexpr int kNetworkModeFp16 = 2;

// nvinfer's form of a manifest value: numbers as JSON writes them, lists joined with ';'.
std::string nvinfer_value(const nlohmann::json& v) {
  if (v.is_array()) {
    std::string out;
    for (const auto& item : v) {
      out += (out.empty() ? "" : ";") + nvinfer_value(item);
    }
    return out;
  }
  if (v.is_string()) {
    return v.get<std::string>();
  }
  return v.dump();
}

}  // namespace

std::vector<ManifestModel> read_manifest(const std::string& path,
                                         std::vector<std::string>* defects) {
  std::vector<ManifestModel> out;
  const std::string name = name_of(path);
  nlohmann::json doc;
  try {
    std::ifstream in(path);
    if (!in) {
      defects->push_back(name + ": the model manifest cannot be read");
      return out;
    }
    doc = nlohmann::json::parse(in);
  } catch (const nlohmann::json::exception& e) {
    defects->push_back(name + ": the model manifest is not JSON (" + e.what() + ")");
    return out;
  }
  if (doc.value("schema", std::string()) != kManifestSchema) {
    defects->push_back(name + ": schema is not " + std::string(kManifestSchema));
    return out;
  }
  const std::filesystem::path root = std::filesystem::absolute(path).parent_path();
  for (const auto& e : doc.value("models", nlohmann::json::array())) {
    try {
      ManifestModel m;
      m.name = e.at("name").get<std::string>();
      m.role = e.at("role").get<std::string>();
      m.precision = e.at("precision").get<std::string>();
      m.onnx = (root / e.at("onnx").get<std::string>()).lexically_normal().string();
      m.labels = (root / e.at("labels").get<std::string>()).lexically_normal().string();
      for (const auto& [key, value] : e.at("input").items()) {
        m.input.emplace_back(key, nvinfer_value(value));
      }
      out.push_back(std::move(m));
    } catch (const nlohmann::json::exception& ex) {
      defects->push_back(name + ": an entry lacks a field (" + ex.what() + ")");
    }
  }
  return out;
}

std::string engine_precision(const ManifestModel& model) {
  return model.precision == "int8_qdq" ? "int8" : "fp16";
}

const ManifestModel* select_model(const std::vector<ManifestModel>& models, const std::string& role,
                                  const std::string& precision, std::vector<std::string>* defects) {
  for (const ManifestModel& m : models) {
    if (m.role == role && engine_precision(m) == precision) {
      return &m;
    }
  }
  defects->push_back("manifest.json: no " + role + " model at precision " + precision);
  return nullptr;
}

bool render_model_config(const ManifestModel& model, const RenderRequest& r,
                         std::vector<std::string>* defects) {
  const std::string name = name_of(r.template_path);
  const std::size_t before = defects->size();
  KeyFile kf;
  GError* err = nullptr;
  if (g_key_file_load_from_file(kf.file.get(), r.template_path.c_str(), G_KEY_FILE_KEEP_COMMENTS,
                                &err) == FALSE) {
    defects->push_back(name + ": the template cannot be read (" +
                       (err != nullptr ? err->message : "") + ")");
    if (err != nullptr) {
      g_error_free(err);
    }
    return false;
  }
  GKeyFile* f = kf.file.get();
  const std::vector<std::string> labels = read_labels(model.labels, defects);

  // nvinfer writes a built engine beside the ONNX it read, and beside the real file when that is a
  // link (DeepStream 9.2, measured: the serialise path was under the read-only model folder). The
  // ONNX is therefore copied into the writable engine folder and the engine lands there.
  std::error_code ec;
  std::filesystem::create_directories(r.engine_dir, ec);
  const std::filesystem::path link =
      std::filesystem::path(r.engine_dir) / (model.name + "." + model.precision + ".onnx");
  std::filesystem::remove(link, ec);
  std::filesystem::copy_file(model.onnx, link, std::filesystem::copy_options::overwrite_existing,
                             ec);
  if (ec) {
    defects->push_back(name + ": cannot copy " + model.onnx + " into " + r.engine_dir + " (" +
                       ec.message() + ")");
  }
  // The fp32 graph is built FP16. The explicitly quantised graph is built without the FP16 flag:
  // TensorRT 10 runs its Q/DQ layers in INT8 by themselves (explicit quantization needs no
  // precision flag, "Working with Quantized Types"), and the layers ModelOpt kept in FP32 (the
  // head) stay FP32. nvinfer would not set the INT8 flag anyway without a calibration file.
  const int network_mode = model.precision == "int8_qdq" ? kNetworkModeFp32 : kNetworkModeFp16;
  const std::string engine = link.string() + "_b" + std::to_string(r.batch) + "_gpu" +
                             std::to_string(r.gpu_id) + "_" + precision_of(network_mode) +
                             ".engine";

  for (const auto& [key, value] : model.input) {
    g_key_file_set_value(f, kGroup, key.c_str(), value.c_str());
  }
  g_key_file_set_string(f, kGroup, "onnx-file", link.c_str());
  g_key_file_set_string(f, kGroup, "model-engine-file", engine.c_str());
  g_key_file_set_string(f, kGroup, "labelfile-path", model.labels.c_str());
  g_key_file_set_integer(f, kGroup, "num-detected-classes", static_cast<gint>(labels.size()));
  g_key_file_set_integer(f, kGroup, "batch-size", static_cast<gint>(r.batch));
  g_key_file_set_integer(f, kGroup, "gpu-id", r.gpu_id);
  g_key_file_set_integer(f, kGroup, "network-mode", network_mode);
  g_key_file_set_string(f, kGroup, "custom-lib-path", r.parser_lib.c_str());
  if (r.interval >= 0) {
    g_key_file_set_integer(f, kGroup, "interval", r.interval);
  }
  if (!r.operate_on_class_ids.empty()) {
    std::vector<gint> ids(r.operate_on_class_ids.begin(), r.operate_on_class_ids.end());
    g_key_file_set_integer_list(f, kGroup, "operate-on-class-ids", ids.data(), ids.size());
  }
  if (g_key_file_save_to_file(f, r.out_path.c_str(), &err) == FALSE) {
    defects->push_back(name + ": cannot write " + r.out_path + " (" +
                       (err != nullptr ? err->message : "") + ")");
    if (err != nullptr) {
      g_error_free(err);
    }
  }
  if (defects->size() == before) {
    read_nvinfer_config(r.out_path, defects);
  }
  return defects->size() == before;
}

RenderedConfigs render_engine_configs(const EngineConfigRequest& r,
                                      std::vector<std::string>* defects) {
  RenderedConfigs out;
  const std::vector<ManifestModel> models = read_manifest(r.manifest, defects);
  const ManifestModel* objects = select_model(models, "objects", r.precision, defects);
  if (objects == nullptr) {
    return out;
  }
  const std::filesystem::path configs(r.configs_dir);
  const std::filesystem::path engines(r.engine_dir);
  RenderRequest req;
  req.engine_dir = r.engine_dir;
  req.parser_lib = r.parser_lib;
  req.gpu_id = r.gpu_id;
  req.batch = r.batch;
  req.interval = r.interval;
  req.template_path = (configs / "objects.txt").string();
  req.out_path = (engines / "objects.txt").string();
  if (render_model_config(*objects, req, defects)) {
    out.objects = RenderedModel{req.out_path, objects->name, engine_precision(*objects)};
  }
  if (r.face_path.empty()) {
    return out;
  }
  const ManifestModel* faces = select_model(models, "faces", r.precision, defects);
  if (faces == nullptr) {
    return out;
  }
  req.out_path = (engines / "faces.txt").string();
  if (r.face_path == "P") {
    std::vector<std::string> ignored;
    const std::vector<std::string> labels = read_labels(objects->labels, &ignored);
    const auto person = std::find(labels.begin(), labels.end(), "person");
    if (person == labels.end()) {
      defects->push_back(name_of(objects->labels) + ": no \"person\" line for face path P");
      return out;
    }
    req.template_path = (configs / "faces_secondary.txt").string();
    req.operate_on_class_ids = {static_cast<int>(person - labels.begin())};
  } else if (r.face_path == "F") {
    req.template_path = (configs / "faces_primary.txt").string();
  } else {
    defects->push_back("face path " + r.face_path + " is neither P nor F");
    return out;
  }
  if (render_model_config(*faces, req, defects)) {
    out.faces = RenderedModel{req.out_path, faces->name, engine_precision(*faces)};
  }
  return out;
}

}  // namespace op::video_engine
