// The tracker capture line and the store of the detections entering the tracker (no GPU).
#include "core/tracker_capture.hpp"

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace op::video_engine {
namespace {

using nlohmann::json;

FrameRecord record() {
  FrameRecord r;
  r.video_ref = "7";
  r.frame.t_s = 1.5;
  r.frame.size = FrameSize{1280, 720};
  r.frame.inferred = true;
  ObjectObs o;
  o.target_id = 4;
  o.detector = 1;
  o.class_id = 0;
  o.left = 10;
  o.top = 20;
  o.width = 30;
  o.height = 40;
  o.confidence = 0.75F;
  r.frame.objects.push_back(o);
  r.frame.terminated = {9};
  return r;
}

TrackerInput detection() {
  TrackerInput d;
  d.detector = 1;
  d.class_id = 2;
  d.left = 11;
  d.top = 21;
  d.width = 31;
  d.height = 41;
  d.confidence = 0.5F;
  return d;
}

TargetSnapshot target(std::uint64_t id, int state) {
  TargetSnapshot t;
  t.id = id;
  t.class_id = 0;
  t.left = 1;
  t.top = 2;
  t.width = 3;
  t.height = 4;
  t.confidence = 0.25F;
  t.age = 17;
  t.state = state;
  t.visibility = 0.5F;
  t.frame_num = 120;
  return t;
}

TEST(TrackerCapture, TheLineStaysReadableAsARecordMetaLine) {
  const FrameRecord r = record();
  CaptureExtras extras;
  extras.detections.push_back(detection());
  const FrameRecord back = from_json_line(capture_line(r, extras));
  EXPECT_EQ(back.video_ref, "7");
  EXPECT_DOUBLE_EQ(back.frame.t_s, 1.5);
  ASSERT_EQ(back.frame.objects.size(), 1U);
  EXPECT_EQ(back.frame.objects[0].target_id, 4U);
  EXPECT_EQ(back.frame.terminated, (std::vector<std::uint64_t>{9}));
}

TEST(TrackerCapture, TheDetectionsThatEnterTheTrackerAreCarried) {
  CaptureExtras extras;
  extras.detections.push_back(detection());
  const json line = json::parse(capture_line(record(), extras));
  ASSERT_EQ(line.at("detections").size(), 1U);
  const json& d = line.at("detections")[0];
  EXPECT_EQ(d.at("gie"), 1);
  EXPECT_EQ(d.at("class"), 2);
  EXPECT_EQ(d.at("ltwh"), (json::array({11.0F, 21.0F, 31.0F, 41.0F})));
  EXPECT_FLOAT_EQ(d.at("conf").get<float>(), 0.5F);
}

TEST(TrackerCapture, ShadowAndTerminatedTargetsCarryTheirState) {
  CaptureExtras extras;
  extras.shadow.push_back(target(5, 2));
  extras.terminated.push_back(target(9, 4));
  const json line = json::parse(capture_line(record(), extras));
  const json& shadow = line.at("shadow")[0];
  EXPECT_EQ(shadow.at("id"), 5);
  EXPECT_EQ(shadow.at("state_name"), "inactive");
  EXPECT_EQ(shadow.at("age"), 17);
  EXPECT_EQ(shadow.at("frame"), 120);
  const json& ended = line.at("terminated_info")[0];
  EXPECT_EQ(ended.at("id"), 9);
  EXPECT_EQ(ended.at("state_name"), "projected");
  EXPECT_EQ(line.at("terminated"), (json::array({9})));
}

TEST(TrackerCapture, TheTrackersOwnConfidenceIsAddedToEachObject) {
  CaptureExtras extras;
  extras.tracker_confidence = {0.625F};
  const json line = json::parse(capture_line(record(), extras));
  EXPECT_FLOAT_EQ(line.at("objects")[0].at("tracker_conf").get<float>(), 0.625F);
  extras.tracker_confidence = {0.1F, 0.2F};
  EXPECT_THROW(capture_line(record(), extras), std::invalid_argument);
  extras.tracker_confidence.clear();
  EXPECT_FALSE(
      json::parse(capture_line(record(), extras)).at("objects")[0].contains("tracker_conf"));
}

TEST(TrackerCapture, StateNamesFollowTheTrackerEnum) {
  EXPECT_STREQ(tracker_state_name(1), "active");
  EXPECT_STREQ(tracker_state_name(3), "tentative");
  EXPECT_STREQ(tracker_state_name(5), "quasi_active");
  EXPECT_STREQ(tracker_state_name(42), "unknown");
  EXPECT_STREQ(tracker_state_name(-1), "unknown");
}

TEST(InputStore, AFrameIsTakenOnceBySlotAndPts) {
  InputStore store(8);
  store.put(1, 1000, {detection()});
  store.put(2, 1000, {});
  EXPECT_FALSE(store.take(3, 1000).has_value());
  EXPECT_FALSE(store.take(1, 999).has_value());
  const auto got = store.take(1, 1000);
  ASSERT_TRUE(got.has_value());
  EXPECT_EQ(got->size(), 1U);
  EXPECT_FALSE(store.take(1, 1000).has_value());
  EXPECT_EQ(store.size(), 1U);
}

TEST(InputStore, TheOldestFramesGoFirstWhenNoneIsTaken) {
  InputStore store(3);
  for (std::uint64_t pts = 1; pts <= 5; ++pts) {
    store.put(0, pts, {});
  }
  EXPECT_EQ(store.size(), 3U);
  EXPECT_FALSE(store.take(0, 1).has_value());
  EXPECT_FALSE(store.take(0, 2).has_value());
  EXPECT_TRUE(store.take(0, 3).has_value());
}

TEST(InputStore, AChurnOfTakenFramesKeepsTheStoreWithinItsBound) {
  InputStore store(2);
  for (std::uint64_t pts = 1; pts <= 100; ++pts) {
    store.put(0, pts, {});
    EXPECT_TRUE(store.take(0, pts).has_value());
  }
  store.put(0, 200, {});
  store.put(0, 201, {});
  EXPECT_EQ(store.size(), 2U);
  EXPECT_TRUE(store.take(0, 200).has_value());
}

}  // namespace
}  // namespace op::video_engine
