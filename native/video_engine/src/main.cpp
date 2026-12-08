// video_engine: the video engine's service process, its engine builder and its health probe.
//
//   video_engine --media-root DIR ... --config-dir D --models-dir D --engine-dir D
//                --parser-lib F --detector-precision fp16     serve gRPC and /metrics
//   video_engine --build-engines <same flags>                 build missing TensorRT engines
//   video_engine --probe [--probe-address ADDR]               exit 0 when the engine is ready
//
// SIGTERM and SIGINT start the drain: no new video, running videos end at their next closed
// window (or after --drain-seconds), then the process exits.
#include <pthread.h>

#include <chrono>
#include <csignal>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "server/flags.hpp"
#include "server/metrics.hpp"
#include "server/pipeline_factory.hpp"
#include "server/probe.hpp"
#include "server/server.hpp"

namespace {

using namespace op::video_engine;

// Blocks the stop signals in every thread (call before any thread starts), so sigwait() in the
// main thread is the only place they are taken.
sigset_t block_stop_signals() {
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGTERM);
  sigaddset(&set, SIGINT);
  pthread_sigmask(SIG_BLOCK, &set, nullptr);
  return set;
}

int build_engines(const Flags& flags) {
  const std::unique_ptr<VideoPipeline> pipeline =
      make_pipeline(flags.pipeline, PipelineUse::kBuildEngines);
  const BuildReport report = pipeline->build_engines();
  for (const std::string& name : report.built) {
    std::cerr << "video_engine: built engine " << name << '\n';
  }
  for (const std::string& failure : report.failed) {
    std::cerr << "video_engine: engine build failed: " << failure << '\n';
  }
  return report.ok ? 0 : 1;
}

int serve(const Flags& flags) {
  const sigset_t stop = block_stop_signals();
  const std::unique_ptr<VideoPipeline> pipeline =
      make_pipeline(flags.pipeline, PipelineUse::kServe);
  ServerOptions options;
  options.listen = flags.listen;
  options.slots = flags.pipeline.slots;
  options.fresh_slots = flags.fresh_slots;
  options.service.media_roots = flags.media_roots;
  options.service.idle_timeout =
      std::chrono::duration_cast<std::chrono::milliseconds>(flags.idle_timeout);
  EngineServer server(*pipeline, options);
  const MetricsEndpoint metrics(
      *pipeline, [&server] { return server.service().counts(); }, flags.metrics_listen);
  const v1::EngineStatus status = server.service().status();
  std::cerr << "video_engine: serving on " << flags.listen << ", metrics on "
            << flags.metrics_listen
            << (status.ready() ? ", ready" : ", NOT ready: " + status.not_ready_reason()) << '\n';
  int signal_number = 0;
  sigwait(&stop, &signal_number);
  std::cerr << "video_engine: signal " << signal_number << ", draining\n";
  const bool clean = server.drain_and_stop(flags.drain);
  std::cerr << "video_engine: " << (clean ? "drained" : "stopped running videos after the grace")
            << '\n';
  return 0;
}

int run(int argc, char** argv) {
  const auto parsed = parse_flags(std::vector<std::string>(argv, argv + argc));
  if (const auto* reason = std::get_if<std::string>(&parsed)) {
    std::cerr << "video_engine: " << *reason << '\n' << usage();
    return 2;
  }
  const Flags& flags = std::get<Flags>(parsed);
  if (flags.help) {
    std::cout << usage();
    return 0;
  }
  switch (flags.mode) {
    case Mode::kProbe:
      return probe_engine(flags.probe_address, flags.probe_timeout, std::cerr);
    case Mode::kBuildEngines:
      return build_engines(flags);
    case Mode::kServe:
      return serve(flags);
  }
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "video_engine: " << error.what() << '\n';
  } catch (...) {
    std::cerr << "video_engine: unknown error\n";
  }
  return 1;
}
