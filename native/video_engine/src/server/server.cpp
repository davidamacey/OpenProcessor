#include "server/server.hpp"

#include <grpcpp/health_check_service_interface.h>

#include <stdexcept>

namespace op::video_engine {

namespace {

// Keepalive per https://grpc.io/docs/guides/keepalive/ : the server pings idle connections so a
// vanished client is noticed and its call ends; it accepts client pings 20 s apart (the same
// setting the Triton service of this stack uses), also with no call in flight.
constexpr int kKeepaliveTimeMs = 30'000;
constexpr int kKeepaliveTimeoutMs = 10'000;
constexpr int kMinClientPingIntervalMs = 20'000;

// Calls that hold a thread: K running and K waiting; the rest is for Status, Cancel and health.
constexpr std::uint32_t kSpareThreads = 32;

void set_health(::grpc::Server& server, bool serving) {
  ::grpc::HealthCheckServiceInterface* health = server.GetHealthCheckService();
  if (health == nullptr) {
    return;
  }
  health->SetServingStatus("", serving);
  health->SetServingStatus(v1::VideoEngine::service_full_name(), serving);
}

}  // namespace

EngineServer::EngineServer(VideoPipeline& pipeline, const ServerOptions& options)
    : admission_(options.slots, options.fresh_slots),
      service_(pipeline, admission_, options.service) {
  ::grpc::EnableDefaultHealthCheckService(true);
  ::grpc::ServerBuilder builder;
  builder.AddListeningPort(options.listen, ::grpc::InsecureServerCredentials(), &port_);
  builder.RegisterService(&service_);
  builder.SetMaxReceiveMessageSize(kMaxMessageBytes);
  builder.SetMaxSendMessageSize(kMaxMessageBytes);
  builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIME_MS, kKeepaliveTimeMs);
  builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, kKeepaliveTimeoutMs);
  builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
  builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS,
                             kMinClientPingIntervalMs);
  ::grpc::ResourceQuota quota("video-engine");
  quota.SetMaxThreads(static_cast<int>(2 * options.slots + kSpareThreads));
  builder.SetResourceQuota(quota);
  server_ = builder.BuildAndStart();
  if (!server_ || port_ == 0) {
    throw std::runtime_error("cannot listen on " + options.listen);
  }
  set_health(*server_, service_.status().ready());
}

EngineServer::~EngineServer() {
  if (server_) {
    server_->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(1));
  }
}

void EngineServer::begin_drain() {
  set_health(*server_, false);
  service_.begin_drain();
}

bool EngineServer::drain_and_stop(std::chrono::milliseconds grace) {
  set_health(*server_, false);
  const bool clean = service_.drain(grace);
  server_->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(5));
  return clean;
}

}  // namespace op::video_engine
