// The safety net under the slot count: a running call with no client progress for `idle_after` is
// cancelled from the server, so its handler returns and its slot and pipeline are released.
//
// The handler already ends on a client that cancels, disconnects or passes its deadline
// (ServerContext::IsCancelled, polled every tick), but a handler blocked in ServerWriter::Write
// (the client's flow-control window is full and it neither reads nor closes) or waiting for a
// pipeline that produces nothing never looks again. ServerContext::TryCancel may be called from
// another thread and makes a blocked Write return false
// (https://grpc.github.io/grpc/cpp/classgrpc_1_1_server_context_base.html).
//
// The same hook serves the Cancel call: a stale call of a video that a job restarts must end at
// once, not after the idle timeout, so cancel_video() cancels the contexts of that video's calls.
#pragma once

#include <grpcpp/grpcpp.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <thread>

namespace op::video_engine {

class IdleWatch {
 public:
  explicit IdleWatch(std::chrono::milliseconds idle_after);
  IdleWatch(const IdleWatch&) = delete;
  IdleWatch& operator=(const IdleWatch&) = delete;
  ~IdleWatch();

  // One watched call, from admission to the end of its handler.
  class Entry {
   public:
    Entry(IdleWatch& watch, ::grpc::ServerContext* context, std::string video_ref);
    Entry(const Entry&) = delete;
    Entry& operator=(const Entry&) = delete;
    ~Entry();

    // The call moved: an event reached the client.
    void progress();
    // True once the watch cancelled this call for lack of progress.
    [[nodiscard]] bool fired() const;

   private:
    IdleWatch& watch_;
  };

  // Cancels the context of every watched call of `video_ref` (a Cancel request); the calls end as a
  // client that went away would, so one blocked in a write returns too. Not counted as idle
  // releases.
  void cancel_video(const std::string& video_ref);

  // Calls cancelled for lack of progress since start.
  [[nodiscard]] std::uint64_t released() const { return released_.load(); }
  [[nodiscard]] std::chrono::milliseconds idle_after() const { return idle_after_; }

 private:
  struct Watched {
    ::grpc::ServerContext* context = nullptr;
    std::string video_ref;
    std::chrono::steady_clock::time_point last_progress;
    bool fired = false;
  };

  void loop();

  const std::chrono::milliseconds idle_after_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::map<const Entry*, Watched> watched_;
  bool stop_ = false;
  std::atomic<std::uint64_t> released_{0};
  std::thread thread_;  // declared last: the loop starts once every other member exists
};

}  // namespace op::video_engine
