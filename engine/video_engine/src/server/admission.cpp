#include "server/admission.hpp"

#include <algorithm>
#include <stdexcept>

namespace op::video_engine {

Admission::Admission(std::uint32_t slots, std::uint32_t fresh_slots)
    : slots_(slots), fresh_slots_(fresh_slots) {
  if (slots == 0) {
    throw std::invalid_argument("slots must be at least 1");
  }
  if (fresh_slots > slots) {
    throw std::invalid_argument("fresh_slots must not exceed slots");
  }
}

bool Admission::is_fresh(const Entry& entry) const {
  return entry.request.priority == v1::PRIORITY_FRESH;
}

bool Admission::can_start(const Entry& entry) const {
  if (solo_running_) {
    return false;
  }
  if (entry.request.solo) {
    return running_ == 0;
  }
  if (running_ >= slots_) {
    return false;
  }
  return is_fresh(entry) || backlog_running_ < slots_ - fresh_slots_;
}

std::string Admission::pick() const {
  for (const std::string& ref : line_) {
    const Entry& entry = entries_.at(ref);
    if (entry.cancelled) {
      continue;
    }
    if (can_start(entry)) {
      return ref;
    }
    if (entry.request.solo) {
      return {};
    }
  }
  return {};
}

void Admission::start(const std::string& video_ref) {
  line_.erase(std::find(line_.begin(), line_.end(), video_ref));
  Entry& entry = entries_.at(video_ref);
  entry.running = true;
  ++running_;
  if (!is_fresh(entry)) {
    ++backlog_running_;
  }
  if (entry.request.solo) {
    solo_running_ = true;
  }
}

void Admission::leave_line(const std::string& video_ref) {
  line_.erase(std::find(line_.begin(), line_.end(), video_ref));
  entries_.erase(video_ref);
  cv_.notify_all();
}

Admit Admission::acquire(const AdmissionRequest& request, const std::function<bool()>& gone) {
  std::unique_lock<std::mutex> lock(mu_);
  if (draining_) {
    return Admit::kDraining;
  }
  const std::string& ref = request.video_ref;
  if (!entries_.emplace(ref, Entry{request}).second) {
    return Admit::kDuplicate;
  }
  // Fresh requests go before the first backlog request of the line.
  auto at = line_.end();
  if (request.priority == v1::PRIORITY_FRESH) {
    at = std::find_if(line_.begin(), line_.end(),
                      [this](const std::string& other) { return !is_fresh(entries_.at(other)); });
  }
  line_.insert(at, ref);
  if (pick() != ref && line_.size() > slots_) {
    leave_line(ref);
    return Admit::kFull;
  }
  for (;;) {
    if (draining_) {
      leave_line(ref);
      return Admit::kDraining;
    }
    if (entries_.at(ref).cancelled || (gone && gone())) {
      leave_line(ref);
      return Admit::kGone;
    }
    if (pick() == ref) {
      start(ref);
      cv_.notify_all();
      return Admit::kAdmitted;
    }
    cv_.wait_for(lock, kPollInterval);
  }
}

void Admission::release(const std::string& video_ref) {
  const std::lock_guard<std::mutex> lock(mu_);
  const auto it = entries_.find(video_ref);
  if (it == entries_.end() || !it->second.running) {
    return;
  }
  --running_;
  if (!is_fresh(it->second)) {
    --backlog_running_;
  }
  if (it->second.request.solo) {
    solo_running_ = false;
  }
  entries_.erase(it);
  cv_.notify_all();
}

CancelWhere Admission::cancel(const std::string& video_ref) {
  const std::lock_guard<std::mutex> lock(mu_);
  const auto it = entries_.find(video_ref);
  if (it == entries_.end()) {
    return CancelWhere::kUnknown;
  }
  it->second.cancelled = true;
  cv_.notify_all();
  return it->second.running ? CancelWhere::kRunning : CancelWhere::kWaiting;
}

bool Admission::cancelled(const std::string& video_ref) const {
  const std::lock_guard<std::mutex> lock(mu_);
  const auto it = entries_.find(video_ref);
  return it != entries_.end() && it->second.cancelled;
}

void Admission::begin_drain() {
  const std::lock_guard<std::mutex> lock(mu_);
  draining_ = true;
  cv_.notify_all();
}

bool Admission::wait_idle(std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(mu_);
  return cv_.wait_for(lock, timeout, [this] { return entries_.empty(); });
}

AdmissionSnapshot Admission::snapshot() const {
  const std::lock_guard<std::mutex> lock(mu_);
  return AdmissionSnapshot{slots_, fresh_slots_, running_,
                           static_cast<std::uint32_t>(line_.size())};
}

}  // namespace op::video_engine
