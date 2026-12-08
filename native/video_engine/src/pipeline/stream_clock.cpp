#include "pipeline/stream_clock.hpp"

#include <algorithm>
#include <cmath>

namespace op::video_engine {

StreamClock::StreamClock() { reset(); }

void StreamClock::reset() {
  const std::lock_guard<std::mutex> lock(mu_);
  gst_segment_init(&segment_, GST_FORMAT_TIME);
  primary_start_s_.reset();
  text_start_s_.reset();
}

void StreamClock::note_stream_start(StreamKind kind, const GstSegment& segment,
                                    std::uint64_t pts_ns) {
  if (segment.format != GST_FORMAT_TIME) {
    return;
  }
  const guint64 position = std::max<guint64>(pts_ns, segment.start);
  guint64 stream_time = 0;
  const int sign =
      gst_segment_to_stream_time_full(&segment, GST_FORMAT_TIME, position, &stream_time);
  if (sign == 0) {
    return;
  }
  const double start_s = static_cast<double>(sign) * static_cast<double>(stream_time) / 1e9;
  const std::lock_guard<std::mutex> lock(mu_);
  std::optional<double>& slot = kind == StreamKind::kPrimary ? primary_start_s_ : text_start_s_;
  slot = slot ? std::min(*slot, start_s) : start_s;
}

double StreamClock::start_s_locked() const {
  // libavformat: a text stream's start is taken when nothing else starts, or when it is less than
  // a second before the earliest audio or video start.
  if (!primary_start_s_) {
    return text_start_s_.value_or(0.0);
  }
  if (text_start_s_ && *primary_start_s_ > *text_start_s_ &&
      *primary_start_s_ - *text_start_s_ < 1.0) {
    return *text_start_s_;
  }
  return *primary_start_s_;
}

std::int64_t StreamClock::seek_position_ns(double t_s) const {
  const std::lock_guard<std::mutex> lock(mu_);
  return std::llround((t_s + start_s_locked()) * 1e9);
}

namespace {

struct StartWatch {
  StreamClock* clock;
  StreamKind kind;
};

GstPadProbeReturn on_first_buffer(GstPad* pad, GstPadProbeInfo* info, gpointer data) {
  GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
  if (buffer == nullptr || !GST_BUFFER_PTS_IS_VALID(buffer)) {
    return GST_PAD_PROBE_OK;
  }
  GstEvent* ev = gst_pad_get_sticky_event(pad, GST_EVENT_SEGMENT, 0);
  if (ev == nullptr) {
    return GST_PAD_PROBE_OK;
  }
  const GstSegment* segment = nullptr;
  gst_event_parse_segment(ev, &segment);
  const auto* watch = static_cast<const StartWatch*>(data);
  watch->clock->note_stream_start(watch->kind, *segment, GST_BUFFER_PTS(buffer));
  gst_event_unref(ev);
  return GST_PAD_PROBE_REMOVE;
}

void on_demuxer_pad(GstElement* /*demuxer*/, GstPad* pad, gpointer clock) {
  GstCaps* caps = gst_pad_get_current_caps(pad);
  if (caps == nullptr) {
    caps = gst_pad_query_caps(pad, nullptr);
  }
  const GstStructure* st = gst_caps_get_size(caps) > 0 ? gst_caps_get_structure(caps, 0) : nullptr;
  const gchar* name = st != nullptr ? gst_structure_get_name(st) : "";
  const bool primary =
      g_str_has_prefix(name, "video/") != FALSE || g_str_has_prefix(name, "audio/") != FALSE;
  gst_caps_unref(caps);
  auto* watch = new StartWatch{static_cast<StreamClock*>(clock),
                               primary ? StreamKind::kPrimary : StreamKind::kText};
  gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, &on_first_buffer, watch,
                    [](gpointer w) { delete static_cast<StartWatch*>(w); });
}

}  // namespace

void watch_stream_starts(GstElement* demuxer, StreamClock* clock) {
  g_signal_connect(demuxer, "pad-added", G_CALLBACK(&on_demuxer_pad), clock);
}

void StreamClock::set_segment(const GstSegment& segment) {
  if (segment.format != GST_FORMAT_TIME) {
    return;
  }
  const std::lock_guard<std::mutex> lock(mu_);
  gst_segment_copy_into(&segment, &segment_);
}

double StreamClock::presentation_time_s(std::uint64_t pts_ns) const {
  const std::lock_guard<std::mutex> lock(mu_);
  guint64 position = pts_ns;
  // The conversion is defined for positions inside the segment; a position past its stop is read
  // as the stop.
  if (segment_.stop != GST_CLOCK_TIME_NONE) {
    position = std::min<guint64>(position, segment_.stop);
  }
  guint64 stream_time = 0;
  const int sign =
      gst_segment_to_stream_time_full(&segment_, GST_FORMAT_TIME, position, &stream_time);
  const double start_s = start_s_locked();
  if (sign == 0) {
    return static_cast<double>(pts_ns) / 1e9 - start_s;
  }
  return static_cast<double>(sign) * static_cast<double>(stream_time) / 1e9 - start_s;
}

}  // namespace op::video_engine
