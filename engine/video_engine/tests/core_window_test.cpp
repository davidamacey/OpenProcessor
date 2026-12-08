// The window builder on recorded frames: window bounds, event order, tracks, stills.
#include <gtest/gtest.h>

#include "core_replay.hpp"

namespace op::video_engine {
namespace {

using testing::RecordingSink;

TEST(WindowBuilder, AWindowClosesAtSixtySecondsOfMedia) {
  RecordingSink sink;
  WindowBuilder b(testing::request(1.0), testing::coco_detectors(), sink, testing::kShadowAge);
  testing::replay(testing::plain_frames(1.0, 130.0), b);
  const auto w = sink.windows();
  ASSERT_EQ(w.size(), 3U);
  EXPECT_EQ(w[0].window_no(), 1U);
  EXPECT_DOUBLE_EQ(w[0].start_s(), 0.0);
  EXPECT_DOUBLE_EQ(w[0].end_s(), 59.0);
  EXPECT_EQ(w[0].counters().stills(), 60U);
  EXPECT_EQ(w[0].counters().frames_decoded(), 60U);
  EXPECT_DOUBLE_EQ(w[1].start_s(), 60.0);
  EXPECT_FALSE(w[1].done());
  EXPECT_DOUBLE_EQ(w[2].end_s(), 130.0);
  EXPECT_TRUE(w[2].done());
}

TEST(WindowBuilder, AWindowClosesAtSixtyFourStills) {
  RecordingSink sink;
  WindowBuilder b(testing::request(0.25), testing::coco_detectors(), sink, testing::kShadowAge);
  testing::replay(testing::plain_frames(0.25, 40.0), b);
  const auto w = sink.windows();
  ASSERT_EQ(w.size(), 3U);
  EXPECT_EQ(w[0].counters().stills(), kWindowMaxStills);
  EXPECT_DOUBLE_EQ(w[0].end_s(), 15.75);
  EXPECT_DOUBLE_EQ(w[1].start_s(), 16.0);
  EXPECT_EQ(w[1].counters().stills(), kWindowMaxStills);
  EXPECT_TRUE(w[2].done());
}

TEST(WindowBuilder, AStillNeverFollowsItsWindowEnd) {
  RecordingSink sink;
  WindowBuilder b(testing::request(0.5), testing::coco_detectors(), sink, testing::kShadowAge);
  testing::replay(testing::plain_frames(0.1, 150.0), b);
  // Every still lies inside the window whose end comes next in the stream, and nothing follows
  // the window with `done`.
  std::vector<double> pending;
  bool done = false;
  for (const auto& e : sink.events) {
    ASSERT_FALSE(done) << "an event followed the last window";
    if (e.has_still()) {
      pending.push_back(e.still().t_s());
    } else if (e.has_window_end()) {
      for (double t : pending) {
        EXPECT_GE(t, e.window_end().start_s());
        EXPECT_LE(t, e.window_end().end_s());
      }
      pending.clear();
      done = e.window_end().done();
    }
  }
  EXPECT_TRUE(done);
  EXPECT_TRUE(pending.empty());
}

TEST(WindowBuilder, ATrackEndedInWindowTwoIsListedThereOnce) {
  RecordingSink sink;
  WindowBuilder b(testing::request(5.0), testing::coco_detectors(), sink, testing::kShadowAge);
  testing::replay(testing::fixture("tracks_two_windows.jsonl"), b);
  const auto w = sink.windows();
  ASSERT_EQ(w.size(), 2U);
  // Window 1: the person (first sight, track 1) ended by the tracker at 8 s.
  ASSERT_EQ(w[0].tracks_size(), 1);
  EXPECT_EQ(w[0].tracks(0).track_no(), 1U);
  EXPECT_EQ(w[0].tracks(0).class_name(), "person");
  EXPECT_DOUBLE_EQ(w[0].tracks(0).start_s(), 0.0);
  EXPECT_DOUBLE_EQ(w[0].tracks(0).end_s(), 5.0);
  EXPECT_EQ(w[0].tracks(0).n_frames(), 6U);
  // Window 2: the car ended at 66 s (listed once although the tracker listed it twice), then
  // the dog, live at end of stream, ended in the last window.
  ASSERT_EQ(w[1].tracks_size(), 2);
  EXPECT_EQ(w[1].tracks(0).track_no(), 2U);
  EXPECT_EQ(w[1].tracks(0).class_name(), "car");
  EXPECT_DOUBLE_EQ(w[1].tracks(0).end_s(), 65.0);
  EXPECT_EQ(w[1].tracks(1).track_no(), 3U);
  EXPECT_EQ(w[1].tracks(1).class_name(), "dog");
  EXPECT_TRUE(w[1].done());
}

TEST(WindowBuilder, TrackNumbersRestartAtOnePerRequest) {
  for (int run = 0; run < 2; ++run) {
    RecordingSink sink;
    WindowBuilder b(testing::request(5.0), testing::coco_detectors(), sink, testing::kShadowAge);
    testing::replay(testing::fixture("tracks_two_windows.jsonl"), b);
    const auto w = sink.windows();
    ASSERT_FALSE(w.empty());
    ASSERT_GT(w[0].tracks_size(), 0);
    EXPECT_EQ(w[0].tracks(0).track_no(), 1U) << "run " << run;
  }
}

TEST(WindowBuilder, AFaceCarriesItsPersonsTrack) {
  RecordingSink sink;
  WindowBuilder b(testing::request(1.0), testing::coco_detectors(), sink, testing::kShadowAge);
  testing::replay(testing::fixture("tracks_two_windows.jsonl"), b);
  const auto stills = sink.stills();
  ASSERT_GT(stills.size(), 2U);
  const v1::Still& at2 = stills[2];
  ASSERT_DOUBLE_EQ(at2.t_s(), 2.0);
  ASSERT_EQ(at2.faces_size(), 1);
  EXPECT_EQ(at2.faces(0).class_name(), "face");
  EXPECT_EQ(at2.faces(0).track_no(), 1U);
  ASSERT_EQ(at2.objects_size(), 1);
  EXPECT_EQ(at2.objects(0).track_no(), 1U);
}

TEST(WindowBuilder, ClassesAndFacesFollowTheRequest) {
  v1::AnalyseRequest req = testing::request(1.0, 0, false);
  req.add_classes("car");
  RecordingSink sink;
  WindowBuilder b(req, testing::coco_detectors(), sink, testing::kShadowAge);
  testing::replay(testing::fixture("tracks_two_windows.jsonl"), b);
  ASSERT_EQ(sink.stills().size(), 71U);
  for (const auto& s : sink.stills()) {
    EXPECT_EQ(s.faces_size(), 0);
    for (const auto& o : s.objects()) {
      EXPECT_EQ(o.class_name(), "car");
      EXPECT_EQ(o.track_no(), 1U);
    }
  }
}

TEST(WindowBuilder, BoxesOfARotatedClipAreInTheDisplayedFrame) {
  RecordingSink sink;
  WindowBuilder b(testing::request(1.0), testing::coco_detectors(), sink, testing::kShadowAge);
  testing::replay(testing::fixture("rot90.jsonl"), b);
  const auto stills = sink.stills();
  ASSERT_EQ(stills.size(), 1U);
  EXPECT_EQ(stills[0].width(), 1080U);
  EXPECT_EQ(stills[0].height(), 1920U);
  ASSERT_EQ(stills[0].objects_size(), 1);
  const v1::Box& box = stills[0].objects(0).box();
  EXPECT_FLOAT_EQ(box.x1(), 0.5F);
  EXPECT_FLOAT_EQ(box.y1(), 0.5F);
  EXPECT_FLOAT_EQ(box.x2(), 1.0F);
  EXPECT_FLOAT_EQ(box.y2(), 1.0F);
}

TEST(WindowBuilder, AStillIsOnAnInferredFrame) {
  RecordingSink sink;
  WindowBuilder b(testing::request(0.5), testing::coco_detectors(), sink, testing::kShadowAge);
  const auto records = testing::fixture("interval.jsonl");
  testing::replay(records, b);
  const auto stills = sink.stills();
  ASSERT_EQ(stills.size(), 4U);
  // Marks at 0, 0.5, 1.0, 1.5: 0.5 and 1.5 fall on frames without detections, so the still
  // waits for the next inferred frame.
  EXPECT_DOUBLE_EQ(stills[0].t_s(), 0.0);
  EXPECT_DOUBLE_EQ(stills[1].t_s(), 0.6);
  EXPECT_DOUBLE_EQ(stills[2].t_s(), 1.0);
  EXPECT_DOUBLE_EQ(stills[3].t_s(), 1.6);
  for (const auto& s : stills) {
    for (const auto& r : records) {
      if (r.frame.t_s == s.t_s()) {
        EXPECT_TRUE(r.frame.inferred) << s.t_s();
      }
    }
  }
}

TEST(WindowBuilder, MaxStillsAndSkippedStills) {
  RecordingSink sink;
  WindowBuilder b(testing::request(1.0, 3), testing::coco_detectors(), sink, testing::kShadowAge);
  auto frames = testing::plain_frames(1.0, 10.0);
  frames[1].still = StillOutcome::kSkipped;
  testing::replay(frames, b);
  const auto w = sink.windows();
  ASSERT_EQ(w.size(), 1U);
  EXPECT_EQ(w[0].counters().stills(), 3U);
  EXPECT_EQ(w[0].counters().stills_skipped(), 1U);
  EXPECT_EQ(sink.stills().size(), 3U);
}

TEST(WindowBuilder, ARefusalIsTheOnlyEvent) {
  RecordingSink sink;
  WindowBuilder b(testing::request(1.0), testing::coco_detectors(), sink, testing::kShadowAge);
  EXPECT_FALSE(b.finish());
  v1::Refusal r;
  r.set_code(v1::VIDEO_CODEC);
  b.refuse(r);
  testing::replay(testing::plain_frames(1.0, 3.0), b);
  ASSERT_EQ(sink.events.size(), 1U);
  EXPECT_TRUE(sink.events[0].has_refusal());
}

TEST(FrameRecord, ALineRoundTrips) {
  const auto records = testing::fixture("tracks_two_windows.jsonl");
  ASSERT_EQ(records.size(), 71U);
  const FrameRecord& r = records[2];
  const FrameRecord back = from_json_line(to_json_line(r));
  EXPECT_EQ(back.video_ref, "clip-a");
  EXPECT_DOUBLE_EQ(back.frame.t_s, 2.0);
  ASSERT_EQ(back.frame.objects.size(), 2U);
  EXPECT_EQ(back.frame.objects[0].target_id, 900001U);
  EXPECT_EQ(back.frame.objects[1].target_id, kUntracked);
  EXPECT_EQ(back.frame.objects[1].parent_target_id, 900001U);
}

}  // namespace
}  // namespace op::video_engine
