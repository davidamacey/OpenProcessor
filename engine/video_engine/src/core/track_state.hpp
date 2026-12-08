// Per-request track accumulator: one TrackEnded per tracker target, however many frames saw it.
//
// The tracker's 64-bit target id never leaves the engine: a request numbers its tracks from 1 in
// order of first sight. A track ends when the tracker lists it as terminated
// (NVDS_TRACKER_TERMINATED_LIST_META), at end of stream, or, as a safety net, when it has not been
// seen for `expiry_frames` frames of its video. That expiry must exceed the tracker's
// maxShadowTrackingAge: otherwise a target the tracker still holds in shadow mode (and may
// re-associate) is ended here, and one object becomes two tracks.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "core/box_math.hpp"
#include "core/events.hpp"

namespace op::video_engine {

// Frames without a sighting after which a track is ended by the safety net.
inline constexpr std::uint32_t kTrackExpiryFrames = 150;

// True when an expiry of `expiry_frames` leaves the tracker's shadow tracking intact.
bool expiry_exceeds_shadow_age(std::uint32_t expiry_frames, std::uint32_t max_shadow_tracking_age);

// Quality of a detection as a track's best box: larger, further from the frame edges and more
// confident is better; a box touching an edge scores 0 (an object cut by the frame is a poor
// picture of it).
float best_box_score(float left, float top, float width, float height, float confidence,
                     FrameSize frame);

// One sighting of a tracked object, in displayed-frame pixels.
struct Sighting {
  std::uint64_t target_id = 0;
  std::string class_name;
  double t_s = 0.0;
  float left = 0.0F;
  float top = 0.0F;
  float width = 0.0F;
  float height = 0.0F;
  float confidence = 0.0F;
  bool detected = false;  // a detection of an inferred frame, not a box the tracker carried
  FrameSize frame;
};

class TrackBook {
 public:
  // Throws std::invalid_argument when the expiry does not exceed the shadow age.
  TrackBook(std::uint32_t expiry_frames, std::uint32_t max_shadow_tracking_age);

  // Records a sighting at the request's frame number `frame_no`; returns the track number.
  std::uint32_t observe(const Sighting& s, std::uint64_t frame_no);

  [[nodiscard]] std::optional<std::uint32_t> track_no_of(std::uint64_t target_id) const;

  // Ends the target if it is live; empty when it is not (never seen, or already ended).
  std::optional<v1::TrackEnded> end(std::uint64_t target_id);

  // Ends every live track not seen for more than the expiry before `frame_no`.
  std::vector<v1::TrackEnded> reap(std::uint64_t frame_no);

  // Ends every live track (end of stream), in track-number order.
  std::vector<v1::TrackEnded> end_all();

  [[nodiscard]] std::size_t live() const { return live_.size(); }

 private:
  struct Track {
    std::uint32_t track_no = 0;
    std::string class_name;
    double start_s = 0.0;
    double end_s = 0.0;
    std::uint64_t last_frame_no = 0;
    std::uint32_t n_frames = 0;
    float best_score = -1.0F;
    double best_t_s = 0.0;
    v1::Box best_box;
    float best_confidence = 0.0F;
  };

  static v1::TrackEnded summary(const Track& t);

  std::uint32_t expiry_frames_;
  std::uint32_t next_track_no_ = 1;
  std::map<std::uint64_t, Track> live_;
  std::map<std::uint64_t, std::uint32_t> numbers_;  // latest track number of every target seen
};

}  // namespace op::video_engine
