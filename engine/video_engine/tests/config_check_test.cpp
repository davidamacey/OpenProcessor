// The start checks refuse a defective nvinfer or tracker config by name.
#include "pipeline/config_check.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "core/track_state.hpp"

namespace op::video_engine {
namespace {

std::string cfg(const std::string& name) {
  return std::string(OP_VE_FIXTURES) + "/configs/" + name;
}

bool any_names(const std::vector<std::string>& defects, const std::string& file,
               const std::string& words) {
  for (const auto& d : defects) {
    if (d.rfind(file + ": ", 0) == 0 && d.find(words) != std::string::npos) {
      return true;
    }
  }
  return false;
}

TEST(ConfigCheck, ASoundPrimaryConfigPassesWithItsFacts) {
  std::vector<std::string> defects;
  const NvinferConfig c = read_nvinfer_config(cfg("pgie_good.txt"), &defects);
  EXPECT_TRUE(defects.empty()) << defects.front();
  EXPECT_EQ(c.gie_id, 1);
  EXPECT_EQ(c.batch_size, 16);
  EXPECT_EQ(c.interval, 1);
  EXPECT_EQ(precision_of(c.network_mode), "fp16");
  EXPECT_EQ(c.labels_file, cfg("labels.txt"));
  EXPECT_EQ(c.onnx_file, std::string(OP_VE_FIXTURES) + "/models/detector.onnx");
  const auto labels = read_labels(c.labels_file, &defects);
  ASSERT_EQ(labels.size(), 3U);
  EXPECT_EQ(labels[2], "car");
}

TEST(ConfigCheck, ASoundSecondaryFaceConfigPasses) {
  std::vector<std::string> defects;
  const NvinferConfig c = read_nvinfer_config(cfg("sgie_faces_good.txt"), &defects);
  EXPECT_TRUE(defects.empty()) << defects.front();
  EXPECT_EQ(c.process_mode, 2);
  EXPECT_EQ(c.operate_on_gie_id, 1);
  ASSERT_EQ(c.operate_on_class_ids.size(), 1U);
  EXPECT_EQ(c.operate_on_class_ids[0], 0);
}

TEST(ConfigCheck, ADefectiveNvinferConfigIsRefusedByName) {
  std::vector<std::string> defects;
  read_nvinfer_config(cfg("pgie_defective.txt"), &defects);
  const std::string f = "pgie_defective.txt";
  EXPECT_TRUE(any_names(defects, f, "infer-dims")) << defects.size();
  EXPECT_TRUE(any_names(defects, f, "neither onnx-file nor model-engine-file"));
  EXPECT_TRUE(any_names(defects, f, "cluster-mode"));
  EXPECT_TRUE(any_names(defects, f, "box parser"));

  defects.clear();
  read_nvinfer_config(cfg("sgie_no_parent.txt"), &defects);
  EXPECT_TRUE(any_names(defects, "sgie_no_parent.txt", "operate-on-gie-id"));

  defects.clear();
  read_nvinfer_config(cfg("no_group.txt"), &defects);
  EXPECT_TRUE(any_names(defects, "no_group.txt", "[property]"));

  defects.clear();
  read_nvinfer_config(cfg("missing.txt"), &defects);
  EXPECT_TRUE(any_names(defects, "missing.txt", "cannot be read"));
}

TEST(ConfigCheck, TheTrackerShadowAgeMustStayBelowTheExpiry) {
  std::vector<std::string> defects;
  EXPECT_EQ(read_tracker_shadow_age(cfg("tracker_ok.yml"), kTrackExpiryFrames, &defects), 51U);
  EXPECT_TRUE(defects.empty()) << defects.front();
  EXPECT_EQ(
      read_tracker_shadow_age(cfg("tracker_shadow_too_long.yml"), kTrackExpiryFrames, &defects),
      150U);
  EXPECT_TRUE(any_names(defects, "tracker_shadow_too_long.yml", "maxShadowTrackingAge"));
}

TEST(ConfigCheck, TheTrackerCaptureNeedsBothListsSwitchedOn) {
  std::vector<std::string> defects;
  check_tracker_capture_outputs(cfg("tracker_capture.yml"), &defects);
  EXPECT_TRUE(defects.empty()) << defects.front();

  check_tracker_capture_outputs(cfg("tracker_capture_half.yml"), &defects);
  ASSERT_EQ(defects.size(), 1U);
  EXPECT_TRUE(any_names(defects, "tracker_capture_half.yml", "outputShadowTracks"));

  defects.clear();
  check_tracker_capture_outputs(cfg("tracker_ok.yml"), &defects);
  EXPECT_EQ(defects.size(), 2U);  // the shipped form names neither key

  defects.clear();
  check_tracker_capture_outputs(cfg("missing.yml"), &defects);
  EXPECT_TRUE(any_names(defects, "missing.yml", "cannot be read"));
}

}  // namespace
}  // namespace op::video_engine
