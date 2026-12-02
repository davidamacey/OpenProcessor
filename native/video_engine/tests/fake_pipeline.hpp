// A VideoPipeline for the server's tests: it records what the server asks and lets the test play
// the pipeline's side by sending events into the sink the server handed over.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "pipeline/engine.hpp"

namespace op::video_engine::testing {

class FakePipeline final : public VideoPipeline {
 public:
  SubmitResult submit(SlotJob job, EventSink& sink) override {
    const std::lock_guard<std::mutex> lock(mu_);
    submitted_.push_back(job.request.video_ref());
    if (no_free_slot_answers > 0) {
      --no_free_slot_answers;
      return SubmitResult::kNoFreeSlot;
    }
    if (submit_result != SubmitResult::kStarted) {
      return submit_result;
    }
    sinks_[job.request.video_ref()] = &sink;
    jobs_[job.request.video_ref()] = job.request;
    cv_.notify_all();
    return SubmitResult::kStarted;
  }

  bool cancel(const std::string& video_ref) override {
    const std::lock_guard<std::mutex> lock(mu_);
    cancelled_.push_back(video_ref);
    cv_.notify_all();
    return sinks_.erase(video_ref) > 0;
  }

  void window_delivered(const std::string& video_ref) override {
    const std::lock_guard<std::mutex> lock(mu_);
    delivered_.push_back(video_ref);
    cv_.notify_all();
  }

  [[nodiscard]] PipelineStats stats() const override {
    const std::lock_guard<std::mutex> lock(mu_);
    return stats_;
  }

  BuildReport build_engines() override { return BuildReport{true, {}, {}}; }

  [[nodiscard]] EngineFacts facts() const override {
    const std::lock_guard<std::mutex> lock(mu_);
    return facts_;
  }

  // -- the test's side ---------------------------------------------------------------------------

  void set_facts(EngineFacts facts) {
    const std::lock_guard<std::mutex> lock(mu_);
    facts_ = std::move(facts);
  }
  void set_stats(PipelineStats stats) {
    const std::lock_guard<std::mutex> lock(mu_);
    stats_ = std::move(stats);
  }

  // Blocks (bounded) until the server has submitted `video_ref`.
  bool wait_started(const std::string& video_ref, std::chrono::milliseconds limit) {
    std::unique_lock<std::mutex> lock(mu_);
    return cv_.wait_for(lock, limit, [&] { return sinks_.count(video_ref) > 0; });
  }
  bool wait_cancelled(const std::string& video_ref, std::chrono::milliseconds limit) {
    std::unique_lock<std::mutex> lock(mu_);
    return cv_.wait_for(lock, limit, [&] {
      return std::count(cancelled_.begin(), cancelled_.end(), video_ref) > 0;
    });
  }
  bool wait_delivered(const std::string& video_ref, std::size_t count,
                      std::chrono::milliseconds limit) {
    std::unique_lock<std::mutex> lock(mu_);
    return cv_.wait_for(lock, limit, [&] {
      return static_cast<std::size_t>(
                 std::count(delivered_.begin(), delivered_.end(), video_ref)) >= count;
    });
  }

  EventSink& sink(const std::string& video_ref) {
    const std::lock_guard<std::mutex> lock(mu_);
    return *sinks_.at(video_ref);
  }
  v1::AnalyseRequest job(const std::string& video_ref) {
    const std::lock_guard<std::mutex> lock(mu_);
    return jobs_.at(video_ref);
  }
  std::vector<std::string> submitted() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return submitted_;
  }
  std::vector<std::string> cancelled() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return cancelled_;
  }

  SubmitResult submit_result = SubmitResult::kStarted;
  // The next submits answer kNoFreeSlot (a slot that frees shortly after a video's last event).
  int no_free_slot_answers = 0;

 private:
  mutable std::mutex mu_;
  std::condition_variable cv_;
  EngineFacts facts_;
  PipelineStats stats_;
  std::map<std::string, EventSink*> sinks_;
  std::map<std::string, v1::AnalyseRequest> jobs_;
  std::vector<std::string> submitted_;
  std::vector<std::string> cancelled_;
  std::vector<std::string> delivered_;
};

// The facts of a card with every engine built.
inline EngineFacts ready_facts() {
  EngineFacts facts;
  facts.models = {ModelFacts{"detector", "fp16", true}, ModelFacts{"faces", "fp16", true}};
  facts.registry_ok = true;
  facts.gpu_name = "Test GPU";
  facts.gpu_uuid = "GPU-test";
  return facts;
}

}  // namespace op::video_engine::testing
