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
  EXPECT_DOUBLE_EQ(clock.presentation_time_s(3'440'000'000ULL), 0.0);
  EXPECT_DOUBLE_EQ(clock.presentation_time_s(4'440'000'000ULL), 1.0);
}

TEST(StreamClock, AResumeSegmentReplacesTheFirstOne) {
  StreamClock clock;
  clock.set_segment(time_segment(66'000'000ULL, 0));
  clock.set_segment(time_segment(5'000'000'000ULL, 5'000'000'000ULL));
  EXPECT_DOUBLE_EQ(clock.presentation_time_s(5'100'000'000ULL), 5.1);
}

TEST(StreamClock, ABufferBeforeTheStartIsNegativeStreamTime) {
  StreamClock clock;
  clock.set_segment(time_segment(1'000'000'000ULL, 1'000'000'000ULL));
  EXPECT_DOUBLE_EQ(clock.presentation_time_s(900'000'000ULL), 0.9);
  clock.set_segment(time_segment(1'000'000'000ULL, 0));
  EXPECT_DOUBLE_EQ(clock.presentation_time_s(900'000'000ULL), -0.1);
}

// The presentation start (libavformat's start_time): the earliest start of the file's audio and
// video streams. Times are seconds from it, as FFmpeg's -ss and every copy FFmpeg writes count
// them.
TEST(StreamClock, AVideoOnlyFileStartsAtItsFirstFrame) {
  StreamClock clock;
  // netflix_meridian: an empty edit of 16 ms, then the media from its first frame (raw PTS 33.4
  // ms).
  const GstSegment media = time_segment(33'366'666ULL, 16'000'000ULL);
  clock.set_segment(media);
  clock.note_stream_start(StreamKind::kPrimary, media, 33'366'666ULL);
  EXPECT_DOUBLE_EQ(clock.presentation_time_s(33'366'666ULL), 0.0);
  EXPECT_NEAR(clock.presentation_time_s(50'050'000ULL), 0.016683, 1e-6);
  // A resume at 10 s seeks to the stream position of 10 s from the presentation start.
  EXPECT_EQ(clock.seek_position_ns(10.0), 10'016'000'000LL);
}

TEST(StreamClock, AVideoAfterItsSoundKeepsItsDelay) {
  StreamClock clock;
  // IMG_0016.MOV: the sound from 0, the picture after an empty edit of 2.4 s.
  const GstSegment video = time_segment(80'000'000ULL, 2'400'000'000ULL);
  clock.note_stream_start(StreamKind::kPrimary, time_segment(0, 0), 0);
  clock.set_segment(video);
  clock.note_stream_start(StreamKind::kPrimary, video, 80'000'000ULL);
  EXPECT_DOUBLE_EQ(clock.presentation_time_s(80'000'000ULL), 2.4);
  EXPECT_EQ(clock.seek_position_ns(10.0), 10'000'000'000LL);
}

TEST(StreamClock, AStreamStartsAtItsFirstBufferClippedToItsSegment) {
  // AAC priming: the first buffer is 0.128 s before the segment's start, so the sound starts at
  // the segment's time (0.3 s here), not 0.128 s earlier.
  StreamClock primed;
  primed.note_stream_start(StreamKind::kPrimary, time_segment(128'000'000ULL, 300'000'000ULL), 0);
  primed.note_stream_start(StreamKind::kPrimary, time_segment(0, 500'000'000ULL), 0);
  EXPECT_NEAR(primed.presentation_time_s(500'000'000ULL), 0.2, 1e-9);
  // A video with B-frames and no edit list starts at its first PTS, two frames in.
  StreamClock reordered;
  reordered.note_stream_start(StreamKind::kPrimary, time_segment(0, 0), 66'666'666ULL);
  EXPECT_DOUBLE_EQ(reordered.presentation_time_s(66'666'666ULL), 0.0);
}

TEST(StreamClock, ATextStreamCountsOnlyWithinASecondBeforeTheRest) {
  StreamClock near;
  near.note_stream_start(StreamKind::kText, time_segment(0, 0), 0);
  near.note_stream_start(StreamKind::kPrimary, time_segment(0, 500'000'000ULL), 0);
  EXPECT_DOUBLE_EQ(near.presentation_time_s(500'000'000ULL), 0.5);
  StreamClock far;
  far.note_stream_start(StreamKind::kText, time_segment(0, 0), 0);
  far.note_stream_start(StreamKind::kPrimary, time_segment(0, 1'500'000'000ULL), 0);
  EXPECT_DOUBLE_EQ(far.presentation_time_s(1'500'000'000ULL), 0.0);
}

TEST(StreamClock, ANewSourceForgetsTheStart) {
  StreamClock clock;
  clock.note_stream_start(StreamKind::kPrimary, time_segment(0, 500'000'000ULL), 0);
  clock.reset();
  EXPECT_DOUBLE_EQ(clock.presentation_time_s(500'000'000ULL), 0.5);
  EXPECT_EQ(clock.seek_position_ns(1.0), 1'000'000'000LL);
}

TEST(StreamClock, ASegmentNotInTimeIsIgnored) {
  StreamClock clock;
  GstSegment bytes;
  gst_segment_init(&bytes, GST_FORMAT_BYTES);
  bytes.start = 1000;
  clock.set_segment(bytes);
  EXPECT_DOUBLE_EQ(clock.presentation_time_s(2'000'000'000ULL), 2.0);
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

// Every audio and video pad of qtdemux through watch_stream_starts (as the slot bin does), and the
// raw PTS and segment of the first video pad's frames.
std::vector<DemuxedFrame> demux_all(const std::string& path, StreamClock* clock) {
  gst_init(nullptr, nullptr);
  struct Collected {
    StreamClock* clock = nullptr;
    GstElement* pipeline = nullptr;
    GstPad* video = nullptr;
    std::vector<DemuxedFrame> frames;
  } got{clock, nullptr, nullptr, {}};
  GstElement* pipeline = gst_pipeline_new(nullptr);
  GstElement* src = gst_element_factory_make("filesrc", nullptr);
  GstElement* demuxer = gst_element_factory_make("qtdemux", nullptr);
  EXPECT_NE(demuxer, nullptr);
  g_object_set(src, "location", path.c_str(), nullptr);
  gst_bin_add_many(GST_BIN(pipeline), src, demuxer, nullptr);
  gst_element_link(src, demuxer);
  got.pipeline = pipeline;
  watch_stream_starts(demuxer, clock);
  g_signal_connect(
      demuxer, "pad-added", G_CALLBACK(+[](GstElement*, GstPad* pad, gpointer data) {
        auto* c = static_cast<Collected*>(data);
        GstElement* sink = gst_element_factory_make("fakesink", nullptr);
        g_object_set(sink, "sync", FALSE, "async", FALSE, nullptr);
        gst_bin_add(GST_BIN(c->pipeline), sink);
        GstPad* sink_pad = gst_element_get_static_pad(sink, "sink");
        gst_pad_link(pad, sink_pad);
        gst_element_sync_state_with_parent(sink);
        if (c->video == nullptr && g_str_has_prefix(GST_PAD_NAME(pad), "video") != FALSE) {
          c->video = pad;
          gst_pad_add_probe(
              sink_pad,
              static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER |
                                           GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM),
              [](GstPad*, GstPadProbeInfo* info, gpointer d) {
                auto* cc = static_cast<Collected*>(d);
                if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) != 0) {
                  cc->frames.push_back(
                      DemuxedFrame{GST_BUFFER_PTS(GST_PAD_PROBE_INFO_BUFFER(info))});
                } else if (GstEvent* ev = GST_PAD_PROBE_INFO_EVENT(info);
                           ev != nullptr && GST_EVENT_TYPE(ev) == GST_EVENT_SEGMENT) {
                  const GstSegment* segment = nullptr;
                  gst_event_parse_segment(ev, &segment);
                  cc->clock->set_segment(*segment);
                }
                return GST_PAD_PROBE_OK;
              },
              c, nullptr);
        }
        gst_object_unref(sink_pad);
      }),
      &got);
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

// tests/fixtures/video/lead_video_only.mp4: 15 frames at 30 fps (H.264, two B-frames) after an
// empty edit of 0.5 s and no other stream, the shape of set V's netflix_meridian (16 ms). FFmpeg's
// start_time is 0.5, so its -ss 0 and every copy it writes show the first frame at 0.
TEST(StreamClock, TheFirstFrameOfAVideoOnlyFileAfterAnEmptyEditIsAtZero) {
  StreamClock clock;
  const std::vector<DemuxedFrame> frames =
      demux_all(std::string(OP_VE_FIXTURES) + "/video/lead_video_only.mp4", &clock);
  ASSERT_EQ(frames.size(), 15U);
  EXPECT_NEAR(clock.presentation_time_s(frames.front().pts_ns), 0.0, 1e-3);
  EXPECT_EQ(clock.seek_position_ns(0.2), 700'000'000LL);
}

// tests/fixtures/video/lead_video_audio.mp4: the same picture after an empty edit of 0.5 s, with
// AAC sound from 0 (the shape of an iPhone Live clip, IMG_0016.MOV: 2.4 s). FFmpeg's start_time is
// the sound's 0, so the first frame stays at 0.5 s.
TEST(StreamClock, TheFirstFrameOfAVideoAfterItsSoundKeepsItsDelay) {
  StreamClock clock;
  const std::vector<DemuxedFrame> frames =
      demux_all(std::string(OP_VE_FIXTURES) + "/video/lead_video_audio.mp4", &clock);
  ASSERT_EQ(frames.size(), 15U);
  EXPECT_NEAR(clock.presentation_time_s(frames.front().pts_ns), 0.5, 1e-3);
  EXPECT_EQ(clock.seek_position_ns(0.2), 200'000'000LL);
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
    shown.push_back(clock.presentation_time_s(f.pts_ns));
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
        return clock.presentation_time_s(pts);
      });
  ASSERT_EQ(read.frames.size(), frames.size());
  for (std::size_t i = 0; i < frames.size(); ++i) {
    EXPECT_DOUBLE_EQ(read.frames[i].frame.t_s, clock.presentation_time_s(frames[i].pts_ns));
  }
  // The frame meta list keeps the order it was added in; the first demuxed frame is at 0.
  EXPECT_NEAR(read.frames.front().frame.t_s, 0.0, 1e-3);
  nvds_destroy_batch_meta(batch);
}

}  // namespace
}  // namespace op::video_engine
