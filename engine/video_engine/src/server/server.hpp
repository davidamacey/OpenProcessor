// The listening gRPC server around EngineService: message sizes, keepalive, thread bound, the
// standard health service.
#pragma once

#include <grpcpp/grpcpp.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

#include "pipeline/engine.hpp"
#include "server/admission.hpp"
#include "server/service.hpp"

namespace op::video_engine {

// A message is a still of up to 8 MiB (the pipeline skips a larger one) plus its boxes, either way.
inline constexpr int kMaxMessageBytes = 16 * 1024 * 1024;

struct ServerOptions {
  std::string listen = "0.0.0.0:50051";
  std::uint32_t slots = 16;
  std::uint32_t fresh_slots = 2;
  ServiceOptions service;
};

class EngineServer {
 public:
  // Starts serving. Throws std::runtime_error when the address cannot be bound and
  // std::invalid_argument for a slot shape that Admission refuses.
  EngineServer(VideoPipeline& pipeline, const ServerOptions& options);
  EngineServer(const EngineServer&) = delete;
  EngineServer& operator=(const EngineServer&) = delete;
  ~EngineServer();

  [[nodiscard]] int port() const { return port_; }
  [[nodiscard]] const EngineService& service() const { return service_; }

  // Health goes NOT_SERVING and no new video is admitted; running ones go on.
  void begin_drain();

  // SIGTERM path: health goes NOT_SERVING, no new video is admitted, running ones end at their
  // next window end (or after `grace`), then the server stops. True when all ended inside `grace`.
  bool drain_and_stop(std::chrono::milliseconds grace);

 private:
  Admission admission_;
  EngineService service_;
  std::unique_ptr<::grpc::Server> server_;
  int port_ = 0;
};

}  // namespace op::video_engine
