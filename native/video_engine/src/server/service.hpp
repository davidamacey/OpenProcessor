// The VideoEngine gRPC service: admits a request, hands it to the pipeline and streams the events
// back; Status and Cancel. Sync API: a call holds one thread while it runs, and at most K run and
// K wait, so the thread count is bounded by the slot count.
// https://grpc.github.io/grpc/cpp/classgrpc_1_1_server_builder.html (SetSyncServerOption)
#pragma once

#include <grpcpp/grpcpp.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "pipeline/engine.hpp"
#include "server/admission.hpp"
#include "server/idle_watch.hpp"
#include "video_engine_v1.grpc.pb.h"

namespace op::video_engine {

class EventQueue;

struct ServiceOptions {
  // A request's path must lie under one of these absolute folders (the engine's read-only mounts).
  std::vector<std::string> media_roots;
  // The pipeline frees a slot shortly after a video's last event, so a job admitted at once can
  // meet kNoFreeSlot; it is offered again for this long before the call answers UNAVAILABLE.
  std::chrono::milliseconds slot_wait{10'000};
  // A running call with no event written to its client for this long is cancelled and its slot
  // released. Above the client's own wait for the next event (360 s at 16 slots), so a healthy
  // client always acts first and this only catches one that cannot.
  std::chrono::milliseconds idle_timeout{600'000};
};

// What the metrics endpoint reads from the service beside the pipeline's own totals.
struct ServiceCounts {
  std::uint32_t slots_held = 0;           // admitted calls holding a slot now
  std::uint64_t idle_releases_total = 0;  // calls cancelled for lack of client progress
};

class EngineService final : public v1::VideoEngine::Service {
 public:
  EngineService(VideoPipeline& pipeline, Admission& admission, ServiceOptions options);

  ::grpc::Status Analyse(::grpc::ServerContext* context, const v1::AnalyseRequest* request,
                         ::grpc::ServerWriter<v1::AnalyseEvent>* writer) override;
  ::grpc::Status Status(::grpc::ServerContext* context, const v1::StatusRequest* request,
                        v1::EngineStatus* reply) override;
  ::grpc::Status Cancel(::grpc::ServerContext* context, const v1::CancelRequest* request,
                        v1::CancelReply* reply) override;

  // Refuses new work. A running video is cancelled at the end of its next window and its call ends
  // UNAVAILABLE with the time to resume from; a window already closed is never lost.
  void begin_drain();
  // After begin_drain: waits up to `grace` for the running calls, then ends the rest at once.
  // True when every call ended inside the grace.
  bool drain(std::chrono::milliseconds grace);
  [[nodiscard]] bool draining() const { return draining_.load(); }

  // The same readiness Status reports.
  [[nodiscard]] v1::EngineStatus status() const;

  [[nodiscard]] ServiceCounts counts() const;

 private:
  [[nodiscard]] ::grpc::Status stream(::grpc::ServerContext* context, IdleWatch::Entry& watch,
                                      const std::string& video_ref, EventQueue& queue,
                                      ::grpc::ServerWriter<v1::AnalyseEvent>* writer);

  VideoPipeline& pipeline_;
  Admission& admission_;
  const ServiceOptions options_;
  IdleWatch idle_watch_;
  std::atomic<bool> draining_{false};
  std::atomic<bool> force_stop_{false};
};

}  // namespace op::video_engine
