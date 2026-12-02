// Rendering the detectors' nvinfer configs from the model manifest and the templates.
#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "pipeline/config_check.hpp"

namespace op::video_engine {
namespace {

namespace fs = std::filesystem;

// A copy of the fixture manifest with placeholder graphs (the repository ignores *.onnx), and an
// engine folder, under a fresh temporary folder.
struct Workspace {
  fs::path root;
  fs::path models;
  fs::path engines;

  Workspace() {
    root = fs::temp_directory_path() /
           ("op-ve-render-" + std::to_string(::getpid()) + "-" +
            ::testing::UnitTest::GetInstance()->current_test_info()->name());
    fs::remove_all(root);
    models = root / "models";
    engines = root / "engines";
    fs::create_directories(root);
    fs::copy(std::string(OP_VE_FIXTURES) + "/manifest", models, fs::copy_options::recursive);
    for (const char* graph : {"yolo26_small/model.fp32.onnx", "yolo26_small/model.int8_qdq.onnx",
                              "scrfd_10g/model.fp32.onnx"}) {
      std::ofstream(models / graph) << "placeholder";
    }
  }
  ~Workspace() { fs::remove_all(root); }
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  Workspace(Workspace&&) = delete;
  Workspace& operator=(Workspace&&) = delete;

  EngineConfigRequest request(const std::string& precision, const std::string& face_path) const {
    EngineConfigRequest r;
    r.manifest = (models / "manifest.json").string();
    r.configs_dir = OP_VE_CONFIGS;
    r.engine_dir = engines.string();
    r.parser_lib = "/opt/openprocessor/video-engine/lib/libop_video_parsers.so";
    r.precision = precision;
    r.face_path = face_path;
    r.batch = 16;
    r.interval = 2;
    return r;
  }
};

std::string value(const std::string& config, const std::string& key) {
  std::ifstream in(config);
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind(key + "=", 0) == 0) {
      return line.substr(key.size() + 1);
    }
  }
  return "<missing>";
}

TEST(ConfigRender, TheObjectDetectorFromTheManifest) {
  Workspace w;
  std::vector<std::string> defects;
  const RenderedConfigs r = render_engine_configs(w.request("fp16", ""), &defects);
  ASSERT_TRUE(defects.empty()) << defects.front();
  EXPECT_EQ(r.objects.name, "yolo26_small");
  EXPECT_EQ(r.objects.precision, "fp16");
  EXPECT_TRUE(r.faces.config.empty());

  const NvinferConfig c = read_nvinfer_config(r.objects.config, &defects);
  EXPECT_TRUE(defects.empty()) << defects.front();
  const fs::path link = w.engines / "yolo26_small.fp32.onnx";
  EXPECT_EQ(c.onnx_file, link.string());
  // A copy, not a link: nvinfer serialises a built engine beside the real file a link points to,
  // and the model folder is read-only (the first GPU build failed to write there).
  EXPECT_TRUE(fs::is_regular_file(link));
  EXPECT_FALSE(fs::is_symlink(link));
  std::ifstream copy(link);
  std::string text;
  std::getline(copy, text);
  EXPECT_EQ(text, "placeholder");
  // The path nvinfer serialises a built engine to (nvdsinfer_model_builder.cpp).
  EXPECT_EQ(c.engine_file, link.string() + "_b16_gpu0_fp16.engine");
  EXPECT_EQ(c.network_mode, 2);
  EXPECT_EQ(c.batch_size, 16);
  EXPECT_EQ(c.interval, 2);
  EXPECT_EQ(c.num_classes, 3);
  EXPECT_EQ(c.labels_file, (w.models / "yolo26_small" / "labels.txt").string());
  EXPECT_EQ(value(r.objects.config, "infer-dims"), "3;640;640");
  EXPECT_EQ(value(r.objects.config, "offsets"), "0.0;0.0;0.0");
  EXPECT_EQ(value(r.objects.config, "symmetric-padding"), "1");
  EXPECT_NEAR(std::stod(value(r.objects.config, "net-scale-factor")), 1.0 / 255.0, 1e-12);
  EXPECT_EQ(value(r.objects.config, "pre-cluster-threshold"), "0.25");  // the template's, kept
}

TEST(ConfigRender, TheInt8GraphIsBuiltWithoutTheFp16Flag) {
  Workspace w;
  std::vector<std::string> defects;
  const RenderedConfigs r = render_engine_configs(w.request("int8", ""), &defects);
  ASSERT_TRUE(defects.empty()) << defects.front();
  EXPECT_EQ(r.objects.precision, "int8");
  const NvinferConfig c = read_nvinfer_config(r.objects.config, &defects);
  EXPECT_EQ(c.network_mode, 0);
  EXPECT_EQ(c.engine_file,
            (w.engines / "yolo26_small.int8_qdq.onnx").string() + "_b16_gpu0_fp32.engine");
}

TEST(ConfigRender, FacePathPRunsOnThePersonIdOfTheLabels) {
  Workspace w;
  std::vector<std::string> defects;
  const RenderedConfigs r = render_engine_configs(w.request("fp16", "P"), &defects);
  ASSERT_TRUE(defects.empty()) << defects.front();
  const NvinferConfig f = read_nvinfer_config(r.faces.config, &defects);
  EXPECT_TRUE(defects.empty()) << defects.front();
  EXPECT_EQ(r.faces.name, "scrfd_10g");
  EXPECT_EQ(f.process_mode, 2);
  EXPECT_EQ(f.operate_on_gie_id, 1);
  EXPECT_EQ(f.operate_on_class_ids, std::vector<int>{0});
  EXPECT_EQ(f.num_classes, 1);
  EXPECT_EQ(value(r.faces.config, "symmetric-padding"), "0");
  EXPECT_EQ(value(r.faces.config, "offsets"), "127.5;127.5;127.5");

  // The person id comes from the labels file, not a literal.
  std::ofstream(w.models / "yolo26_small" / "labels.txt") << "bicycle\ncar\nperson\n";
  defects.clear();
  const RenderedConfigs moved = render_engine_configs(w.request("fp16", "P"), &defects);
  ASSERT_TRUE(defects.empty()) << defects.front();
  EXPECT_EQ(read_nvinfer_config(moved.faces.config, &defects).operate_on_class_ids,
            std::vector<int>{2});
}

TEST(ConfigRender, FacePathFIsASecondPrimaryDetector) {
  Workspace w;
  std::vector<std::string> defects;
  const RenderedConfigs r = render_engine_configs(w.request("fp16", "F"), &defects);
  ASSERT_TRUE(defects.empty()) << defects.front();
  const NvinferConfig f = read_nvinfer_config(r.faces.config, &defects);
  EXPECT_EQ(f.process_mode, 1);
  EXPECT_EQ(f.gie_id, 2);
}

TEST(ConfigRender, AMissingModelOrABadManifestIsRefused) {
  Workspace w;
  std::vector<std::string> defects;
  render_engine_configs(w.request("int8", "P"), &defects);  // no int8 face graph
  ASSERT_EQ(defects.size(), 1U);
  EXPECT_NE(defects[0].find("no faces model at precision int8"), std::string::npos);

  std::ofstream(w.models / "manifest.json") << R"({"schema": "something-else", "models": []})";
  defects.clear();
  render_engine_configs(w.request("fp16", ""), &defects);
  ASSERT_FALSE(defects.empty());
  EXPECT_NE(defects[0].find("schema"), std::string::npos);
}

TEST(ConfigRender, TheShippedTemplatesAndTrackerPassTheChecks) {
  std::vector<std::string> defects;
  EXPECT_EQ(read_tracker_shadow_age(std::string(OP_VE_CONFIGS) + "/tracker_nvdcf_perf.yml", 150,
                                    &defects),
            51U);
  EXPECT_TRUE(defects.empty()) << defects.front();
}

}  // namespace
}  // namespace op::video_engine
