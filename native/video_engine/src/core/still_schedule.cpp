#include "core/still_schedule.hpp"

#include <cmath>

namespace op::video_engine {

StillSchedule::StillSchedule(double every_s, std::uint32_t max_stills)
    : every_s_(every_s), max_stills_(max_stills) {}

bool StillSchedule::due(double t_s, bool inferred) const {
  if (!inferred || every_s_ <= 0.0) {
    return false;
  }
  if (max_stills_ != 0 && count_ >= max_stills_) {
    return false;
  }
  return t_s >= next_mark_s_;
}

void StillSchedule::taken(double t_s) {
  ++count_;
  advance(t_s);
}

void StillSchedule::skipped(double t_s) { advance(t_s); }

void StillSchedule::advance(double t_s) {
  // Marks sit on multiples of every_s from media time 0, so a resumed request keeps the marks of
  // the run it continues.
  next_mark_s_ = (std::floor(t_s / every_s_) + 1.0) * every_s_;
}

}  // namespace op::video_engine
