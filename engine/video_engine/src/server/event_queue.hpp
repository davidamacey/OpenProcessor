// The sink one Analyse call hands to the pipeline: events in, one reader out.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>

#include "core/events.hpp"

namespace op::video_engine {

// The pipeline holds a slot back once it has more than two undelivered windows, so a healthy slot
// queues at most three windows of up to kWindowMaxStills stills and one end each. A queue past
// this many events means the pipeline broke that rule: the call is failed instead of growing.
inline constexpr std::size_t kMaxQueuedEvents = 3 * (kWindowMaxStills + 1) + 16;

class EventQueue final : public EventSink {
 public:
  enum class Pop : std::uint8_t { kEvent, kTimeout, kOverflow };

  explicit EventQueue(std::size_t capacity = kMaxQueuedEvents) : capacity_(capacity) {}

  void on_still(v1::Still still) override;
  void on_window_end(v1::WindowEnd window) override;
  void on_refusal(v1::Refusal refusal) override;

  // Waits up to `wait` for the next event, in the order the pipeline sent them.
  [[nodiscard]] Pop pop(v1::AnalyseEvent& out, std::chrono::milliseconds wait);

 private:
  void push(v1::AnalyseEvent event);

  const std::size_t capacity_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<v1::AnalyseEvent> events_;
  bool overflowed_ = false;
};

}  // namespace op::video_engine
