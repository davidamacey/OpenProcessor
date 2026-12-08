#include "server/idle_watch.hpp"

#include <algorithm>
#include <iostream>
#include <utility>

namespace op::video_engine {

namespace {

constexpr std::chrono::milliseconds kMinTick{10};
constexpr std::chrono::milliseconds kMaxTick{1000};

}  // namespace

IdleWatch::IdleWatch(std::chrono::milliseconds idle_after)
    : idle_after_(idle_after), thread_([this] { loop(); }) {}

IdleWatch::~IdleWatch() {
  {
    const std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  thread_.join();
}

void IdleWatch::loop() {
  const std::chrono::milliseconds tick = std::clamp(idle_after_ / 4, kMinTick, kMaxTick);
  std::unique_lock<std::mutex> lock(mu_);
  while (!stop_) {
    cv_.wait_for(lock, tick, [this] { return stop_; });
    if (stop_) {
      return;
    }
    const auto now = std::chrono::steady_clock::now();
    for (auto& [key, watched] : watched_) {
      if (watched.fired || now - watched.last_progress < idle_after_) {
        continue;
      }
      watched.fired = true;
      released_.fetch_add(1);
      std::cerr << "video engine: video " << watched.video_ref << " had no client progress for "
                << std::chrono::duration<double>(idle_after_).count()
                << " s; cancelling its call so its slot is released\n";
      // Under mu_: Entry's destructor takes it, so the context outlives this call.
      watched.context->TryCancel();
    }
  }
}

void IdleWatch::cancel_video(const std::string& video_ref) {
  const std::lock_guard<std::mutex> lock(mu_);
  for (auto& [key, watched] : watched_) {
    if (watched.video_ref == video_ref) {
      watched.context->TryCancel();
    }
  }
}

IdleWatch::Entry::Entry(IdleWatch& watch, ::grpc::ServerContext* context, std::string video_ref)
    : watch_(watch) {
  const std::lock_guard<std::mutex> lock(watch_.mu_);
  watch_.watched_[this] =
      Watched{context, std::move(video_ref), std::chrono::steady_clock::now(), false};
}

IdleWatch::Entry::~Entry() {
  const std::lock_guard<std::mutex> lock(watch_.mu_);
  watch_.watched_.erase(this);
}

void IdleWatch::Entry::progress() {
  const std::lock_guard<std::mutex> lock(watch_.mu_);
  watch_.watched_.at(this).last_progress = std::chrono::steady_clock::now();
}

bool IdleWatch::Entry::fired() const {
  const std::lock_guard<std::mutex> lock(watch_.mu_);
  return watch_.watched_.at(this).fired;
}

}  // namespace op::video_engine
