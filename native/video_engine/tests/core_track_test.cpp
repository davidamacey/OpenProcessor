// The track accumulator, the refusal table, the box maths and the container crop.
#include <gtest/gtest.h>

#include <stdexcept>

#include "core/box_math.hpp"
#include "core/refusal.hpp"
#include "core/track_state.hpp"
#include "core_replay.hpp"

namespace op::video_engine {
namespace {

TEST(TrackExpiry, FailsWhenExpiryIsNotAboveTheShadowAge) {
  EXPECT_FALSE(expiry_exceeds_shadow_age(30, 30));
  EXPECT_FALSE(expiry_exceeds_shadow_age(20, 30));
  EXPECT_TRUE(expiry_exceeds_shadow_age(31, 30));
  EXPECT_THROW(TrackBook(30, 30), std::invalid_argument);
  EXPECT_NO_THROW(TrackBook(31, 30));
  testing::RecordingSink sink;
  EXPECT_THROW(
      WindowBuilder(testing::request(1.0), testing::coco_detectors(), sink, kTrackExpiryFrames),
      std::invalid_argument);
}

Sighting at(std::uint64_t id, double t, bool detected = true, float left = 100) {
  Sighting s;
  s.target_id = id;
  s.class_name = "person";
  s.t_s = t;
  s.left = left;
  s.top = 100;
  s.width = 200;
  s.height = 300;
  s.confidence = 0.9F;
  s.detected = detected;
  s.frame = FrameSize{1920, 1080};
  return s;
}

TEST(TrackBook, NumbersInOrderOfFirstSightAndEndsOnce) {
  TrackBook book(31, 30);
  EXPECT_EQ(book.observe(at(5000, 0.0), 1), 1U);
  EXPECT_EQ(book.observe(at(42, 0.0), 1), 2U);
  EXPECT_EQ(book.observe(at(5000, 0.1), 2), 1U);
  EXPECT_TRUE(book.end(42).has_value());
  EXPECT_FALSE(book.end(42).has_value());
  EXPECT_FALSE(book.end(999).has_value());
}

TEST(TrackBook, TheSafetyNetEndsATrackAfterTheExpiry) {
  TrackBook book(31, 30);
  book.observe(at(7, 0.0), 1);
  EXPECT_TRUE(book.reap(32).empty());
  const auto ended = book.reap(33);
  ASSERT_EQ(ended.size(), 1U);
  EXPECT_EQ(ended[0].track_no(), 1U);
  EXPECT_EQ(book.live(), 0U);
}

TEST(TrackBook, TheBestBoxIsADetectionAwayFromTheEdges) {
  TrackBook book(31, 30);
  book.observe(at(7, 0.0, true, 0), 1);     // touches the left edge
  book.observe(at(7, 1.0, true, 500), 2);   // inside
  book.observe(at(7, 2.0, false, 700), 3);  // a tracker box, not a detection
  const auto ended = book.end(7);
  ASSERT_TRUE(ended.has_value());
  EXPECT_DOUBLE_EQ(ended->best_t_s(), 1.0);
  EXPECT_FLOAT_EQ(ended->best_box().x1(), 500.0F / 1920.0F);
  EXPECT_FLOAT_EQ(ended->score(), 0.9F);
  EXPECT_EQ(ended->n_frames(), 3U);
}

TEST(Refusals, MapTheCodecMatrix) {
  // theoradec (a CPU decoder) and any decoder other than NVDEC.
  const auto theora = refusal_for_decoder("theoradec");
  ASSERT_TRUE(theora.has_value());
  EXPECT_EQ(theora->code(), v1::VIDEO_CODEC);
  EXPECT_FALSE(refusal_for_decoder("nvv4l2decoder").has_value());
  // ProRes: "Your GStreamer installation is missing a plug-in."
  EXPECT_EQ(refusal_for_fault(SourceFault::kMissingPlugin, true, "").code(), v1::VIDEO_CODEC);
  // A missing moov: registration read no video from it, so the demuxer's "no playable streams"
  // is final.
  EXPECT_EQ(refusal_for_fault(SourceFault::kNoPlayableStream, false, "").code(),
            v1::VIDEO_UNREADABLE);
  // A video track qtdemux dropped as a "preview": registration did read it, the prepared copy
  // cures it.
  EXPECT_EQ(refusal_for_fault(SourceFault::kNoPlayableStream, true, "").code(), v1::VIDEO_CODEC);
  EXPECT_EQ(refusal_for_no_video(true).code(), v1::VIDEO_CODEC);
  EXPECT_EQ(refusal_for_no_video(false).code(), v1::VIDEO_UNREADABLE);
  // A truncated moov, a text file.
  EXPECT_EQ(refusal_for_fault(SourceFault::kDemux, true, "").code(), v1::VIDEO_UNREADABLE);
  EXPECT_EQ(refusal_for_fault(SourceFault::kNotAVideo, true, "").code(), v1::VIDEO_UNREADABLE);
  EXPECT_EQ(refusal_for_fault(SourceFault::kDecode, true, "").code(), v1::VIDEO_CORRUPT);
  EXPECT_EQ(refusal_for_fault(SourceFault::kDemux, true, "qtdemux: incomplete").detail(),
            "qtdemux: incomplete");
}

TEST(BoxMath, RotationGivesTheDisplayedFrame) {
  EXPECT_EQ(flip_method_for_rotation(0), 0);
  EXPECT_EQ(flip_method_for_rotation(90), 3);
  EXPECT_EQ(flip_method_for_rotation(180), 2);
  EXPECT_EQ(flip_method_for_rotation(270), 1);
  EXPECT_EQ(flip_method_for_rotation(-90), 1);
  const FrameSize shown = displayed_size(FrameSize{1920, 1080}, 90);
  EXPECT_EQ(shown.width, 1080U);
  EXPECT_EQ(shown.height, 1920U);
  const FrameSize same = displayed_size(FrameSize{1920, 1080}, 180);
  EXPECT_EQ(same.width, 1920U);
  const v1::Box b = normalise_box(-10, 960, 540, 2000, shown);
  EXPECT_FLOAT_EQ(b.x1(), 0.0F);
  EXPECT_FLOAT_EQ(b.y1(), 0.5F);
  EXPECT_FLOAT_EQ(b.x2(), 530.0F / 1080.0F);
  EXPECT_FLOAT_EQ(b.y2(), 1.0F);
}

// set V's gpmf-parser__hero5.mp4: an H.264 picture coded 864x480 with no SPS cropping, shown at
// the 854x480 of its MP4 sample entry.
TEST(BoxMath, AContainerSizeOnTheSameMacroblockGridCropsTheDecodedFrame) {
  const auto fit = fit_to_container(FrameSize{864, 480}, FrameSize{854, 480}, 0);
  ASSERT_TRUE(fit.has_value());
  EXPECT_EQ(fit->crop.width, 854U);
  EXPECT_EQ(fit->crop.height, 480U);
  EXPECT_EQ(fit->shown.width, 854U);
  EXPECT_EQ(fit->shown.height, 480U);

  const auto rows = fit_to_container(FrameSize{1920, 1088}, FrameSize{1920, 1080}, 0);
  ASSERT_TRUE(rows.has_value());
  EXPECT_EQ(rows->crop.width, 1920U);
  EXPECT_EQ(rows->crop.height, 1080U);
}

TEST(BoxMath, TheCropIsInDecodedPixelsAndTheShownSizeIsTurned) {
  for (const int rotation : {90, 270, -90}) {
    const auto fit = fit_to_container(FrameSize{864, 480}, FrameSize{854, 480}, rotation);
    ASSERT_TRUE(fit.has_value());
    EXPECT_EQ(fit->crop.width, 854U);
    EXPECT_EQ(fit->crop.height, 480U);
    EXPECT_EQ(fit->shown.width, 480U);
    EXPECT_EQ(fit->shown.height, 854U);
  }
  const auto half = fit_to_container(FrameSize{864, 480}, FrameSize{854, 480}, 180);
  ASSERT_TRUE(half.has_value());
  EXPECT_EQ(half->shown.width, 854U);
  EXPECT_EQ(half->shown.height, 480U);
}

TEST(BoxMath, NoCropWhenTheContainerAddsNothingOrNamesAnotherSize) {
  EXPECT_FALSE(fit_to_container(FrameSize{1920, 1080}, FrameSize{1920, 1080}, 0).has_value());
  EXPECT_FALSE(fit_to_container(FrameSize{864, 480}, FrameSize{0, 0}, 0).has_value());
  EXPECT_FALSE(fit_to_container(FrameSize{0, 0}, FrameSize{854, 480}, 0).has_value());
  // Larger than the decoded frame: nothing to cut.
  EXPECT_FALSE(fit_to_container(FrameSize{848, 480}, FrameSize{854, 480}, 0).has_value());
  EXPECT_FALSE(fit_to_container(FrameSize{864, 480}, FrameSize{854, 482}, 0).has_value());
  // Off the decoded frame's 16-pixel grid: another size (a scaled track), not padding.
  EXPECT_FALSE(fit_to_container(FrameSize{1920, 1080}, FrameSize{1280, 720}, 0).has_value());
  EXPECT_FALSE(fit_to_container(FrameSize{864, 480}, FrameSize{846, 480}, 0).has_value());
}

}  // namespace
}  // namespace op::video_engine
