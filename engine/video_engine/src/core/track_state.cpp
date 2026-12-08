#include "core/track_state.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace op::video_engine {

bool expiry_exceeds_shadow_age(std::uint32_t expiry_frames, std::uint32_t max_shadow_tracking_age) {
  return expiry_frames > max_shadow_tracking_age;
}

float best_box_score(float left, float top, float width, float height, float confidence,
                     FrameSize frame) {
  if (width <= 0.0F || height <= 0.0F || frame.width == 0 || frame.height == 0) {
    return -1.0F;
  }
  const auto fw = static_cast<float>(frame.width);
  const auto fh = static_cast<float>(frame.height);
  // Area, square-root compressed and capped at a quarter of the frame, so a box four times
  // larger counts twice, and one huge box does not win every track.
  const float area = (width * height) / (fw * fh);
  const float area_term = std::sqrt(std::min(area, 0.25F) / 0.25F);
  // Edge distance: 0 at an edge, 1 from 2 percent of the frame inwards.
  const float margin =
      std::min({left / fw, top / fh, (fw - (left + width)) / fw, (fh - (top + height)) / fh});
  const float edge_term = std::clamp(margin / 0.02F, 0.0F, 1.0F);
  const float conf_term = std::clamp(confidence, 0.0F, 1.0F);
  return area_term * edge_term * (0.5F + 0.5F * conf_term);
}

TrackBook::TrackBook(std::uint32_t expiry_frames, std::uint32_t max_shadow_tracking_age)
    : expiry_frames_(expiry_frames) {
  if (!expiry_exceeds_shadow_age(expiry_frames, max_shadow_tracking_age)) {
    throw std::invalid_argument("track expiry of " + std::to_string(expiry_frames) +
                                " frames does not exceed the tracker's maxShadowTrackingAge of " +
                                std::to_string(max_shadow_tracking_age));
  }
}

std::uint32_t TrackBook::observe(const Sighting& s, std::uint64_t frame_no) {
  auto it = live_.find(s.target_id);
  if (it == live_.end()) {
    Track t;
    // Each track number ends once: a target the safety net ended that shows again (which the
    // expiry rule makes the tracker's own mistake) starts a new track.
    t.track_no = next_track_no_++;
    numbers_[s.target_id] = t.track_no;
    t.class_name = s.class_name;
    t.start_s = s.t_s;
    it = live_.emplace(s.target_id, std::move(t)).first;
  }
  Track& t = it->second;
  t.end_s = s.t_s;
  t.last_frame_no = frame_no;
  ++t.n_frames;
  if (s.detected) {
    const float score = best_box_score(s.left, s.top, s.width, s.height, s.confidence, s.frame);
    if (score > t.best_score) {
      t.best_score = score;
      t.best_t_s = s.t_s;
      t.best_box = normalise_box(s.left, s.top, s.width, s.height, s.frame);
      t.best_confidence = s.confidence;
    }
  }
  return t.track_no;
}

std::optional<std::uint32_t> TrackBook::track_no_of(std::uint64_t target_id) const {
  const auto it = numbers_.find(target_id);
  if (it == numbers_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::optional<v1::TrackEnded> TrackBook::end(std::uint64_t target_id) {
  const auto it = live_.find(target_id);
  if (it == live_.end()) {
    return std::nullopt;
  }
  v1::TrackEnded ended = summary(it->second);
  live_.erase(it);
  return ended;
}

std::vector<v1::TrackEnded> TrackBook::reap(std::uint64_t frame_no) {
  std::vector<v1::TrackEnded> out;
  for (auto it = live_.begin(); it != live_.end();) {
    if (frame_no > it->second.last_frame_no &&
        frame_no - it->second.last_frame_no > expiry_frames_) {
      out.push_back(summary(it->second));
      it = live_.erase(it);
    } else {
      ++it;
    }
  }
  std::sort(out.begin(), out.end(), [](const v1::TrackEnded& a, const v1::TrackEnded& b) {
    return a.track_no() < b.track_no();
  });
  return out;
}

std::vector<v1::TrackEnded> TrackBook::end_all() {
  std::vector<v1::TrackEnded> out;
  out.reserve(live_.size());
  for (const auto& [id, t] : live_) {
    out.push_back(summary(t));
  }
  live_.clear();
  std::sort(out.begin(), out.end(), [](const v1::TrackEnded& a, const v1::TrackEnded& b) {
    return a.track_no() < b.track_no();
  });
  return out;
}

v1::TrackEnded TrackBook::summary(const Track& t) {
  v1::TrackEnded e;
  e.set_track_no(t.track_no);
  e.set_class_name(t.class_name);
  e.set_start_s(t.start_s);
  e.set_end_s(t.end_s);
  e.set_n_frames(t.n_frames);
  if (t.best_score >= 0.0F) {
    e.set_best_t_s(t.best_t_s);
    *e.mutable_best_box() = t.best_box;
    e.set_score(t.best_confidence);
  }
  return e;
}

}  // namespace op::video_engine
