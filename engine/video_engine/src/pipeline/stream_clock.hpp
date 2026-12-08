// A slot's clock: it turns a buffer's PTS into the time shown in the video, counted from the
// presentation start.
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
//
// Every time the engine sends is seconds from the presentation start, not stream time: the start
// FFmpeg gives a file (libavformat demux.c update_stream_timings: the earliest start of its audio
// and video streams; a subtitle or data stream only when it starts less than a second before
// them), which `ffmpeg -ss` counts from ("not offset by the start time of the file" only with
// -seek_timestamp, ffmpeg.html) and which every copy FFmpeg writes starts at (no -copyts). The
// stills, posters, windows, tracks and resume points of the product, its storyboards, clips and
// HLS and remuxed copies, and the player's currentTime on those copies, then share one time base.
// A file whose streams all start late (a video-only MP4 with a leading empty edit) differs from
// stream time by that start; a video whose sound starts at 0 does not. The start is read from
// the demuxer's own pads (watch_stream_starts), so it holds for the original and for its copies.
#pragma once

#include <gst/gst.h>

#include <cstdint>
#include <mutex>
#include <optional>

namespace op::video_engine {

// libavformat sorts a file's streams so: audio and video are primary; subtitle and data are text.
enum class StreamKind : std::uint8_t { kPrimary, kText };

class StreamClock {
 public:
  StreamClock();
  StreamClock(const StreamClock&) = delete;
  StreamClock& operator=(const StreamClock&) = delete;
  StreamClock(StreamClock&&) = delete;
  StreamClock& operator=(StreamClock&&) = delete;
  ~StreamClock() = default;

  // A new source takes the slot: no segment and no start yet (GStreamer sends a segment before the
  // first buffer).
  void reset();

  // The SEGMENT event of the slot's stream. A segment that is not in time is ignored.
  void set_segment(const GstSegment& segment);

  // The first buffer of one of the file's streams, with that stream's segment: the stream starts
  // at the buffer's stream time, clipped to the segment's start (an AAC priming buffer before the
  // segment starts the sound at the segment's time, as FFmpeg's skip_samples does).
  void note_stream_start(StreamKind kind, const GstSegment& segment, std::uint64_t pts_ns);

  // Seconds from the presentation start of a buffer PTS (nanoseconds). Negative before it.
  [[nodiscard]] double presentation_time_s(std::uint64_t pts_ns) const;

  // The stream position (nanoseconds, for a seek) of `t_s` seconds from the presentation start.
  [[nodiscard]] std::int64_t seek_position_ns(double t_s) const;

 private:
  [[nodiscard]] double start_s_locked() const;

  mutable std::mutex mu_;
  GstSegment segment_;
  std::optional<double> primary_start_s_;
  std::optional<double> text_start_s_;
};

// Notes the start of every stream `demuxer` exposes in `clock` (which must outlive the demuxer):
// a probe on each source pad takes the pad's first buffer with a PTS and removes itself. The
// demuxer pushes the stream with the earliest position first, so a stream that starts earlier than
// the video has its first buffer out before the video's first frame reaches the batch reader.
void watch_stream_starts(GstElement* demuxer, StreamClock* clock);

}  // namespace op::video_engine
