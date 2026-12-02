// Who may start analysing next: K slots, some held back for fresh videos, solo requests, a bounded
// waiting line. Pure logic over a mutex and a condition variable; no gRPC, no pipeline.
//
// One engine process per card means one process owns the slot count, so the count lives here and
// not in a store (the Python side's rule against in-process locks is about state shared between
// processes).
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>

#include "core/events.hpp"

namespace op::video_engine {

struct AdmissionRequest {
  std::string video_ref;
  v1::Priority priority = v1::PRIORITY_BACKLOG;  // unspecified counts as backlog
  bool solo = false;
};

enum class Admit : std::uint8_t {
  kAdmitted,   // a slot is held until release()
  kFull,       // K requests are already waiting
  kDuplicate,  // this video_ref is already waiting or running
  kGone,       // the caller gave up (gone() said so) or cancel() reached the waiting request
  kDraining,   // begin_drain() was called
};

enum class CancelWhere : std::uint8_t { kUnknown, kWaiting, kRunning };

struct AdmissionSnapshot {
  std::uint32_t slots = 0;
  std::uint32_t fresh_slots = 0;
  std::uint32_t running = 0;
  std::uint32_t waiting = 0;
};

class Admission {
 public:
  // `fresh_slots` of the `slots` run only fresh videos. Throws std::invalid_argument when slots is
  // 0 or fresh_slots exceeds it.
  Admission(std::uint32_t slots, std::uint32_t fresh_slots);

  // Blocks until the request may start, then returns kAdmitted and the caller owns a slot until
  // release(). The line is fresh before backlog, first come first served inside each. A solo
  // request starts only on an empty engine and nothing starts while it runs; a waiting solo
  // request that cannot start yet holds the line (later requests wait behind it), so a steady
  // stream of others cannot starve it. Waits in short steps and asks `gone` between them (a
  // cheap, non-blocking call: it runs under the lock).
  [[nodiscard]] Admit acquire(const AdmissionRequest& request, const std::function<bool()>& gone);

  // Gives the slot back. Unknown references are ignored.
  void release(const std::string& video_ref);

  // Marks the request cancelled: a waiting one leaves with kGone, a running one sees cancelled().
  [[nodiscard]] CancelWhere cancel(const std::string& video_ref);
  [[nodiscard]] bool cancelled(const std::string& video_ref) const;

  // No new request is admitted; every waiting one leaves with kDraining. Running ones continue.
  void begin_drain();

  // True once no request is waiting or running; gives up after `timeout`.
  [[nodiscard]] bool wait_idle(std::chrono::milliseconds timeout);

  [[nodiscard]] AdmissionSnapshot snapshot() const;

  // How often a waiting request checks `gone`.
  static constexpr std::chrono::milliseconds kPollInterval{100};

 private:
  struct Entry {
    AdmissionRequest request;
    bool running = false;
    bool cancelled = false;
  };

  [[nodiscard]] bool is_fresh(const Entry& entry) const;
  [[nodiscard]] bool can_start(const Entry& entry) const;
  // The reference of the first request that may start now, or "" when none.
  [[nodiscard]] std::string pick() const;
  void start(const std::string& video_ref);
  void leave_line(const std::string& video_ref);

  const std::uint32_t slots_;
  const std::uint32_t fresh_slots_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::map<std::string, Entry> entries_;
  std::deque<std::string> line_;  // waiting references in service order
  std::uint32_t running_ = 0;
  std::uint32_t backlog_running_ = 0;
  bool solo_running_ = false;
  bool draining_ = false;
};

}  // namespace op::video_engine
