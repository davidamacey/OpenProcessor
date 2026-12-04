// A running EngineServer on a loopback port over a FakePipeline, and a client for it.
// Every wait in the server tests is bounded.
#pragma once

#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>

#include <chrono>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "fake_pipeline.hpp"
#include "server/server.hpp"

namespace op::video_engine::testing {

using namespace std::chrono_literals;

inline v1::AnalyseRequest valid_request(const std::string& ref,
                                        v1::Priority priority = v1::PRIORITY_BACKLOG) {
  v1::AnalyseRequest request;
  request.set_video_ref(ref);
  request.set_path("/data/store/originals/" + ref + ".mp4");
  request.set_duration_s(120.0);
  request.set_frame_rate(30.0);
  request.set_sample_every_s(2.0);
  request.set_max_stills(60);
  request.set_priority(priority);
  return request;
}

inline v1::Still still_at(double t_s, std::size_t jpeg_bytes = 16) {
  v1::Still still;
  still.set_t_s(t_s);
  still.set_jpeg(std::string(jpeg_bytes, 'j'));
  still.set_width(640);
  still.set_height(360);
  return still;
}

inline v1::WindowEnd window(std::uint32_t no, double start_s, double end_s, bool done) {
  v1::WindowEnd end;
  end.set_window_no(no);
  end.set_start_s(start_s);
  end.set_end_s(end_s);
  end.set_done(done);
  return end;
}

// One Analyse call read to its end on its own thread.
class StreamCall {
 public:
  StreamCall(v1::VideoEngine::Stub& stub, const v1::AnalyseRequest& request) {
    reader_ = stub.Analyse(&context_, request);
    thread_ = std::thread([this] {
      v1::AnalyseEvent event;
      while (reader_->Read(&event)) {
        const std::lock_guard<std::mutex> lock(mu_);
        events_.push_back(event);
      }
      status_.set_value(reader_->Finish());
    });
    finished_ = status_.get_future();
  }
  StreamCall(const StreamCall&) = delete;
  StreamCall& operator=(const StreamCall&) = delete;
  ~StreamCall() {
    context_.TryCancel();
    if (thread_.joinable()) {
      thread_.join();
    }
  }

  // The final status, or nothing when the call has not ended within `limit`.
  bool ended_within(std::chrono::milliseconds limit) {
    return finished_.wait_for(limit) == std::future_status::ready;
  }
  ::grpc::Status status() { return finished_.get(); }
  [[nodiscard]] std::vector<v1::AnalyseEvent> events() {
    const std::lock_guard<std::mutex> lock(mu_);
    return events_;
  }
  void cancel() { context_.TryCancel(); }

 private:
  ::grpc::ClientContext context_;
  std::unique_ptr<::grpc::ClientReader<v1::AnalyseEvent>> reader_;
  std::thread thread_;
  std::mutex mu_;
  std::vector<v1::AnalyseEvent> events_;
  std::promise<::grpc::Status> status_;
  std::shared_future<::grpc::Status> finished_;
};

struct ServerFixture {
  FakePipeline pipeline;
  std::unique_ptr<EngineServer> server;
  std::unique_ptr<v1::VideoEngine::Stub> stub;
  std::shared_ptr<::grpc::Channel> channel;

  explicit ServerFixture(std::uint32_t slots = 4, std::uint32_t fresh_slots = 0,
                         std::chrono::milliseconds idle_timeout = ServiceOptions{}.idle_timeout) {
    pipeline.set_facts(ready_facts());
    ServerOptions options;
    options.listen = "127.0.0.1:0";
    options.slots = slots;
    options.fresh_slots = fresh_slots;
    options.service.media_roots = {"/data/store", "/data/source/"};
    options.service.slot_wait = 400ms;
    options.service.idle_timeout = idle_timeout;
    server = std::make_unique<EngineServer>(pipeline, options);
    ::grpc::ChannelArguments args;
    args.SetMaxReceiveMessageSize(kMaxMessageBytes);
    args.SetMaxSendMessageSize(kMaxMessageBytes);
    channel = ::grpc::CreateCustomChannel("127.0.0.1:" + std::to_string(server->port()),
                                          ::grpc::InsecureChannelCredentials(), args);
    stub = v1::VideoEngine::NewStub(channel);
  }

  v1::EngineStatus status() {
    ::grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + 5s);
    v1::EngineStatus reply;
    const ::grpc::Status result = stub->Status(&context, v1::StatusRequest(), &reply);
    EXPECT_TRUE(result.ok()) << result.error_message();
    return reply;
  }

  // Waits (bounded) until every one of the engine's slots is free again.
  bool wait_slots_free(std::uint32_t slots) {
    for (int i = 0; i < 200; ++i) {
      if (status().slots_free() == slots) {
        return true;
      }
      std::this_thread::sleep_for(50ms);
    }
    return false;
  }

  // Waits (bounded) until `waiting` requests are in the line.
  bool wait_waiting(std::uint32_t waiting) {
    for (int i = 0; i < 100; ++i) {
      if (status().waiting() == waiting) {
        return true;
      }
      std::this_thread::sleep_for(50ms);
    }
    return false;
  }
};

}  // namespace op::video_engine::testing
