#include "server/probe.hpp"

#include <grpcpp/grpcpp.h>

#include "video_engine_v1.grpc.pb.h"

namespace op::video_engine {

int probe_engine(const std::string& address, std::chrono::milliseconds timeout, std::ostream& out) {
  const auto channel = ::grpc::CreateChannel(address, ::grpc::InsecureChannelCredentials());
  const auto stub = v1::VideoEngine::NewStub(channel);
  ::grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + timeout);
  v1::EngineStatus status;
  const ::grpc::Status result = stub->Status(&context, v1::StatusRequest(), &status);
  if (!result.ok()) {
    out << "not reachable: " << result.error_message() << '\n';
    return 1;
  }
  if (!status.ready()) {
    out << "not ready: " << status.not_ready_reason() << '\n';
    return 1;
  }
  return 0;
}

}  // namespace op::video_engine
