// The slot's stream clock: buffer PTS to stream time through the stream's SEGMENT, and the batch
// reader that stamps every frame with it (no GPU, no DeepStream pipeline).
#include "pipeline/stream_clock.hpp"

#include <gst/gst.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "pipeline/meta_reader.hpp"

namespace op::video_engine {
namespace {

constexpr double kFrame = 1.0 / 30.0;

GstSegment time_segment(guint64 start, guint64 time) {
  GstSegment seg;
  gst_segment_init(&seg, GST_FORMAT_TIME);
  seg.start = start;
  seg.time = time;
  return seg;
}

TEST(StreamClock, ASegmentStartingLateStartsStreamTimeAtItsTime) {
  StreamClock clock;
  // The demuxer's segment of a video whose first DTS is -3.44 s.
  clock.set_segment(time_segment(3'440'000'000ULL, 0));
  EXPECT_DOUBLE_EQ(clock.stream_time_s(3'440'000'000ULL), 0.0);
  EXPECT_DOUBLE_EQ(clock.stream_time_s(4'440'000'000ULL), 1.0);
}

TEST(StreamClock, AResumeSegmentReplacesTheFirstOne) {
  StreamClock clock;
  clock.set_segment(time_segment(66'000'000ULL, 0));
  clock.set_segment(time_segment(5'000'000'000ULL, 5'000'000'000ULL));
  EXPECT_DOUBLE_EQ(clock.stream_time_s(5'100'000'000ULL), 5.1);
}

TEST(StreamClock, ABufferBeforeTheStartIsNegativeStreamTime) {
  StreamClock clock;
  clock.set_segment(time_segment(1'000'000'000ULL, 1'000'000'000ULL));
  EXPECT_DOUBLE_EQ(clock.stream_time_s(900'000'000ULL), 0.9);
  clock.set_segment(time_segment(1'000'000'000ULL, 0));
  EXPECT_DOUBLE_EQ(clock.stream_time_s(900'000'000ULL), -0.1);
}

TEST(StreamClock, ASegmentNotInTimeIsIgnored) {
  StreamClock clock;
  GstSegment bytes;
  gst_segment_init(&bytes, GST_FORMAT_BYTES);
  bytes.start = 1000;
  clock.set_segment(bytes);
  EXPECT_DOUBLE_EQ(clock.stream_time_s(2'000'000'000ULL), 2.0);
}

// What qtdemux sends for an H.264 file with two reorder frames: the raw PTS of every frame of the
// fixture in the decoder's order; the segment the demuxer announced goes to `clock`.
struct DemuxedFrame {
  guint64 pts_ns = 0;
};

std::vector<DemuxedFrame> demux(const std::string& path, StreamClock* clock) {
  gst_init(nullptr, nullptr);
  struct Collected {
    StreamClock* clock = nullptr;
    std::vector<DemuxedFrame> frames;
  } got{clock, {}};
  GError* error = nullptr;
  const std::string desc = "filesrc location=" + path + " ! qtdemux ! fakesink name=sink";
  GstElement* pipeline = gst_parse_launch(desc.c_str(), &error);
  EXPECT_NE(pipeline, nullptr);
  if (pipeline == nullptr) {
    g_clear_error(&error);
    return {};
  }
  GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
  GstPad* pad = gst_element_get_static_pad(sink, "sink");
  gst_pad_add_probe(
      pad, static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_EVENT_BOTH),
      [](GstPad*, GstPadProbeInfo* info, gpointer data) {
        auto* c = static_cast<Collected*>(data);
        if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) != 0) {
          c->frames.push_back(DemuxedFrame{GST_BUFFER_PTS(GST_PAD_PROBE_INFO_BUFFER(info))});
        } else if (GstEvent* ev = GST_PAD_PROBE_INFO_EVENT(info);
                   ev != nullptr && GST_EVENT_TYPE(ev) == GST_EVENT_SEGMENT) {
          const GstSegment* segment = nullptr;
          gst_event_parse_segment(ev, &segment);
          c->clock->set_segment(*segment);
        }
        return GST_PAD_PROBE_OK;
      },
      &got, nullptr);
  gst_object_unref(pad);
  gst_object_unref(sink);
  gst_element_set_state(pipeline, GST_STATE_PLAYING);
  GstBus* bus = gst_element_get_bus(pipeline);
  GstMessage* msg = gst_bus_timed_pop_filtered(
      bus, 20 * GST_SECOND, static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  EXPECT_NE(msg, nullptr);
  if (msg != nullptr) {
    EXPECT_EQ(GST_MESSAGE_TYPE(msg), GST_MESSAGE_EOS);
    gst_message_unref(msg);
  }
  gst_object_unref(bus);
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);
  return got.frames;
}

// tests/fixtures/video/bf2_30fps.mp4: 15 frames at 30 fps, H.264 with two B-frames
// (ffmpeg -bf 2): the first packet's DTS is -0.0667 s and the first frame shows at 0.
TEST(StreamClock, TheFirstFrameOfAVideoWithBFramesIsAtZero) {
  StreamClock clock;
  const std::vector<DemuxedFrame> frames =
      demux(std::string(OP_VE_FIXTURES) + "/video/bf2_30fps.mp4", &clock);
  ASSERT_EQ(frames.size(), 15U);
  // The defect: the raw PTS of the first frame carries the reorder delay.
  EXPECT_NEAR(static_cast<double>(frames.front().pts_ns) / 1e9, 2 * kFrame, 1e-3);

  std::vector<double> shown;
  for (const DemuxedFrame& f : frames) {
    shown.push_back(clock.stream_time_s(f.pts_ns));
  }
  EXPECT_NEAR(shown.front(), 0.0, 1e-3);
  std::sort(shown.begin(), shown.end());
  for (std::size_t k = 0; k < shown.size(); ++k) {
    EXPECT_NEAR(shown[k], static_cast<double>(k) * kFrame, 1e-3) << "frame " << k;
  }
}

TEST(StreamClock, TheBatchReaderStampsAFrameWithItsStreamTime) {
  StreamClock clock;
  const std::vector<DemuxedFrame> frames =
      demux(std::string(OP_VE_FIXTURES) + "/video/bf2_30fps.mp4", &clock);
  ASSERT_FALSE(frames.empty());
  NvDsBatchMeta* batch = nvds_create_batch_meta(16);
  for (const DemuxedFrame& f : frames) {
    NvDsFrameMeta* fm = nvds_acquire_frame_meta_from_pool(batch);
    fm->pad_index = 2;
    fm->buf_pts = f.pts_ns;
    nvds_add_frame_meta_to_batch(batch, fm);
  }
  const BatchRead read =
      read_batch(batch, nullptr, [&clock](std::uint32_t slot, std::uint64_t pts) {
        EXPECT_EQ(slot, 2U);
        return clock.stream_time_s(pts);
      });
  ASSERT_EQ(read.frames.size(), frames.size());
  for (std::size_t i = 0; i < frames.size(); ++i) {
    EXPECT_DOUBLE_EQ(read.frames[i].frame.t_s, clock.stream_time_s(frames[i].pts_ns));
  }
  // The frame meta list keeps the order it was added in; the first demuxed frame is at 0.
  EXPECT_NEAR(read.frames.front().frame.t_s, 0.0, 1e-3);
  nvds_destroy_batch_meta(batch);
}

}  // namespace
}  // namespace op::video_engine
