// What the engine hands back for one video, and where it hands it.
//
// The events are the contract's own messages (proto/video_engine_v1.proto), so the server forwards
// them as they are and the batch CLI prints them; nothing here mirrors the proto by hand.
#pragma once

#include <cstdint>

#include "video_engine_v1.pb.h"

namespace op::video_engine {

// The contract's package is op.video_engine.v1, so its messages are op::video_engine::v1::*.

// A window closes at this much media time or this many stills, whichever comes first. The same
// numbers as WINDOW_MAX_S and WINDOW_MAX_FRAMES in src/domain/video_analysis.py.
inline constexpr double kWindowMaxS = 60.0;
inline constexpr std::uint32_t kWindowMaxStills = 64;

// Receives one video's events, in media order. Calls come from the pipeline's streaming thread,
// one at a time per video, so an implementation must be thread-safe across videos and must not
// block (queue the event and return). After a refusal, or a window end with `done`, no further
// call is made for that video.
class EventSink {
 public:
  EventSink() = default;
  EventSink(const EventSink&) = delete;
  EventSink& operator=(const EventSink&) = delete;
  EventSink(EventSink&&) = delete;
  EventSink& operator=(EventSink&&) = delete;
  virtual ~EventSink() = default;

  virtual void on_still(v1::Still still) = 0;
  virtual void on_window_end(v1::WindowEnd window) = 0;
  virtual void on_refusal(v1::Refusal refusal) = 0;
};

}  // namespace op::video_engine
