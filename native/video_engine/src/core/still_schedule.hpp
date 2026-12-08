// When a still is taken: on the first inferred frame at or after each `sample_every_s` mark of
// media time, at most `max_stills` per request. Only inferred frames qualify, so every box a still
// carries is a detection of that frame, not a box the tracker carried over between detections.
#pragma once

#include <cstdint>

namespace op::video_engine {

class StillSchedule {
 public:
  // every_s <= 0 takes no still; max_stills 0 sets no cap.
  StillSchedule(double every_s, std::uint32_t max_stills);

  [[nodiscard]] bool due(double t_s, bool inferred) const;

  // The still due at t_s was encoded (counts against max_stills) or skipped (it does not); either
  // way the next still waits for the next mark after t_s.
  void taken(double t_s);
  void skipped(double t_s);

  [[nodiscard]] std::uint32_t count() const { return count_; }

 private:
  void advance(double t_s);

  double every_s_;
  std::uint32_t max_stills_;
  double next_mark_s_ = 0.0;
  std::uint32_t count_ = 0;
};

}  // namespace op::video_engine
