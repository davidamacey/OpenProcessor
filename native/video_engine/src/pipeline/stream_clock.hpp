// A slot's stream time: the clock that turns a buffer's PTS into the time shown in the video.
//
// The PTS of a buffer is in the segment's own coordinates, not in stream time. A video with
// B-frames starts its first DTS below zero and the demuxer shifts every timestamp up by that
// amount, so the first frame carries a PTS of two or three frame times (0.067 s at 30 fps with
// two reorder frames; 3.44 s on one speech clip) and the SEGMENT event says where the shown
// stream starts (`start`) and what stream time that is (`time`). GstSegment documents the
// translation: https://gstreamer.freedesktop.org/documentation/gstreamer/gstsegment.html
// (gst_segment_to_stream_time_full). nvstreammux keeps "the original buffer PTS of the input
// frames" in the frame meta (https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/
// DS_plugin_gst-nvstreammux2.html), so the translation is made from the segment the slot's
// converter received. A resume's flushing seek brings a new SEGMENT, which replaces the old one.
#pragma once

#include <gst/gst.h>

#include <cstdint>
#include <mutex>

namespace op::video_engine {

class StreamClock {
 public:
  StreamClock();
  StreamClock(const StreamClock&) = delete;
  StreamClock& operator=(const StreamClock&) = delete;
  StreamClock(StreamClock&&) = delete;
  StreamClock& operator=(StreamClock&&) = delete;
  ~StreamClock() = default;

  // A new source takes the slot: no segment yet (GStreamer sends one before the first buffer).
  void reset();

  // The SEGMENT event of the slot's stream. A segment that is not in time is ignored.
  void set_segment(const GstSegment& segment);

  // Seconds of stream time of a buffer PTS (nanoseconds). Negative before the segment's start.
  [[nodiscard]] double stream_time_s(std::uint64_t pts_ns) const;

 private:
  mutable std::mutex mu_;
  GstSegment segment_;
};

}  // namespace op::video_engine
