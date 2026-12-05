#include "pipeline/stream_clock.hpp"

#include <algorithm>

namespace op::video_engine {

StreamClock::StreamClock() { reset(); }

void StreamClock::reset() {
  const std::lock_guard<std::mutex> lock(mu_);
  gst_segment_init(&segment_, GST_FORMAT_TIME);
}

void StreamClock::set_segment(const GstSegment& segment) {
  if (segment.format != GST_FORMAT_TIME) {
    return;
  }
  const std::lock_guard<std::mutex> lock(mu_);
  gst_segment_copy_into(&segment, &segment_);
}

double StreamClock::stream_time_s(std::uint64_t pts_ns) const {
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
  if (sign == 0) {
    return static_cast<double>(pts_ns) / 1e9;
  }
  return static_cast<double>(sign) * static_cast<double>(stream_time) / 1e9;
}

}  // namespace op::video_engine
