#include "server/event_queue.hpp"

#include <utility>

namespace op::video_engine {

void EventQueue::push(v1::AnalyseEvent event) {
  {
    const std::lock_guard<std::mutex> lock(mu_);
    if (events_.size() >= capacity_) {
      overflowed_ = true;
    } else {
      events_.push_back(std::move(event));
    }
  }
  cv_.notify_one();
}

void EventQueue::on_still(v1::Still still) {
  v1::AnalyseEvent event;
  *event.mutable_still() = std::move(still);
  push(std::move(event));
}

void EventQueue::on_window_end(v1::WindowEnd window) {
  v1::AnalyseEvent event;
  *event.mutable_window_end() = std::move(window);
  push(std::move(event));
}

void EventQueue::on_refusal(v1::Refusal refusal) {
  v1::AnalyseEvent event;
  *event.mutable_refusal() = std::move(refusal);
  push(std::move(event));
}

EventQueue::Pop EventQueue::pop(v1::AnalyseEvent& out, std::chrono::milliseconds wait) {
  std::unique_lock<std::mutex> lock(mu_);
  cv_.wait_for(lock, wait, [this] { return overflowed_ || !events_.empty(); });
  if (overflowed_) {
    return Pop::kOverflow;
  }
  if (events_.empty()) {
    return Pop::kTimeout;
  }
  out = std::move(events_.front());
  events_.pop_front();
  return Pop::kEvent;
}

}  // namespace op::video_engine
