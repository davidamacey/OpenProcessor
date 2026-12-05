// The command line of `video_engine`. Flags only: the entrypoint script maps the environment to
// them, and no C++ code reads an environment variable.
#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace op::video_engine {

enum class Mode : std::uint8_t {
  kServe,         // run the service (default)
  kBuildEngines,  // build every missing TensorRT engine, then exit
  kProbe,         // ask a running engine's Status; exit 0 when it is ready
};

// What the pipeline factory needs to start (server/pipeline_factory.hpp).
struct StartOptions {
  std::uint32_t slots = 16;
  std::string config_dir;          // the nvinfer, mux and tracker configs
  std::string models_dir;          // the model files and their manifest
  std::string engine_dir;          // built TensorRT engines, one folder per engine key
  std::string parser_lib;          // the custom box parser nvinfer loads
  std::string detector_precision;  // "fp16" or "int8"
  // "F" (a primary detector on the whole frame: each face is tracked itself), "P" (secondary
  // detector on persons: a face carries its person's track, so a crowd puts several faces on one
  // track and a close-up with no person box has none) or "none". RV6 chose F: P misses 0.21 of the
  // faces F finds and covers 0.62 of the judged appearances (docs/research/video_trackers.md).
  std::string face_path = "F";
};

struct Flags {
  bool help = false;
  Mode mode = Mode::kServe;
  std::string listen = "0.0.0.0:50051";
  std::string metrics_listen = "0.0.0.0:8002";
  std::uint32_t fresh_slots = 2;
  std::vector<std::string> media_roots;
  std::chrono::seconds drain{30};
  // A running call with no event written to its client for this long is cancelled (slot freed).
  std::chrono::seconds idle_timeout{600};
  StartOptions pipeline;
  std::string probe_address = "127.0.0.1:50051";
  std::chrono::milliseconds probe_timeout{3000};
};

// The flags, or the reason the command line is refused.
[[nodiscard]] std::variant<Flags, std::string> parse_flags(const std::vector<std::string>& args);

[[nodiscard]] std::string usage();

}  // namespace op::video_engine
