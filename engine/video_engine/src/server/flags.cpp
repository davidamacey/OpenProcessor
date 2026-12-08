#include "server/flags.hpp"

#include <getopt.h>

#include <charconv>
#include <string_view>

namespace op::video_engine {

namespace {

enum Opt : int {
  kListen = 256,
  kMetricsListen,
  kSlots,
  kFreshSlots,
  kMediaRoot,
  kDrainSeconds,
  kIdleTimeoutSeconds,
  kConfigDir,
  kModelsDir,
  kEngineDir,
  kParserLib,
  kDetectorPrecision,
  kFacePath,
  kBuildEngines,
  kProbe,
  kProbeAddress,
  kProbeTimeoutMs,
  kHelp,
};

// https://www.gnu.org/software/libc/manual/html_node/Getopt-Long-Options.html
const option kOptions[] = {
    {"listen", required_argument, nullptr, kListen},
    {"metrics-listen", required_argument, nullptr, kMetricsListen},
    {"slots", required_argument, nullptr, kSlots},
    {"fresh-slots", required_argument, nullptr, kFreshSlots},
    {"media-root", required_argument, nullptr, kMediaRoot},
    {"drain-seconds", required_argument, nullptr, kDrainSeconds},
    {"idle-timeout-seconds", required_argument, nullptr, kIdleTimeoutSeconds},
    {"config-dir", required_argument, nullptr, kConfigDir},
    {"models-dir", required_argument, nullptr, kModelsDir},
    {"engine-dir", required_argument, nullptr, kEngineDir},
    {"parser-lib", required_argument, nullptr, kParserLib},
    {"detector-precision", required_argument, nullptr, kDetectorPrecision},
    {"face-path", required_argument, nullptr, kFacePath},
    {"build-engines", no_argument, nullptr, kBuildEngines},
    {"probe", no_argument, nullptr, kProbe},
    {"probe-address", required_argument, nullptr, kProbeAddress},
    {"probe-timeout-ms", required_argument, nullptr, kProbeTimeoutMs},
    {"help", no_argument, nullptr, kHelp},
    {nullptr, 0, nullptr, 0},
};

bool to_uint(const std::string_view text, std::uint32_t& out) {
  const char* end = text.data() + text.size();
  const auto [stop, error] = std::from_chars(text.data(), end, out);
  return error == std::errc() && stop == end && !text.empty();
}

}  // namespace

std::string usage() {
  return "usage: video_engine [--build-engines | --probe] [flags]\n"
         "  --listen ADDR             gRPC address (0.0.0.0:50051)\n"
         "  --metrics-listen ADDR     Prometheus address (0.0.0.0:8002)\n"
         "  --slots N                 source slots K (16)\n"
         "  --fresh-slots N           slots held for fresh videos (2)\n"
         "  --media-root DIR          a folder requests may read from (repeat; at least one)\n"
         "  --drain-seconds N         grace for running videos on SIGTERM (30)\n"
         "  --idle-timeout-seconds N  free a call with no progress to its client after N s (600)\n"
         "  --config-dir DIR --models-dir DIR --engine-dir DIR --parser-lib FILE\n"
         "  --detector-precision fp16|int8   --face-path F|P|none (F)\n"
         "  --probe-address ADDR --probe-timeout-ms N   for --probe\n";
}

std::variant<Flags, std::string> parse_flags(const std::vector<std::string>& args) {
  std::vector<char*> argv;
  std::vector<std::string> owned = args;
  argv.reserve(owned.size() + 1);
  for (std::string& arg : owned) {
    argv.push_back(arg.data());
  }
  argv.push_back(nullptr);

  Flags flags;
  bool build = false;
  bool probe = false;
  optind = 1;
  opterr = 0;
  std::uint32_t number = 0;
  int code = 0;
  while ((code = getopt_long(static_cast<int>(args.size()), argv.data(), "", kOptions, nullptr)) !=
         -1) {
    const std::string value = optarg != nullptr ? optarg : "";
    switch (code) {
      case kListen:
        flags.listen = value;
        break;
      case kMetricsListen:
        flags.metrics_listen = value;
        break;
      case kMediaRoot:
        flags.media_roots.push_back(value);
        break;
      case kConfigDir:
        flags.pipeline.config_dir = value;
        break;
      case kModelsDir:
        flags.pipeline.models_dir = value;
        break;
      case kEngineDir:
        flags.pipeline.engine_dir = value;
        break;
      case kParserLib:
        flags.pipeline.parser_lib = value;
        break;
      case kDetectorPrecision:
        flags.pipeline.detector_precision = value;
        break;
      case kFacePath:
        flags.pipeline.face_path = value;
        break;
      case kProbeAddress:
        flags.probe_address = value;
        break;
      case kBuildEngines:
        build = true;
        break;
      case kProbe:
        probe = true;
        break;
      case kHelp:
        flags.help = true;
        return flags;
      case kSlots:
      case kFreshSlots:
      case kDrainSeconds:
      case kIdleTimeoutSeconds:
      case kProbeTimeoutMs:
        if (!to_uint(value, number)) {
          return "not a whole number: " + value;
        }
        if (code == kSlots) {
          flags.pipeline.slots = number;
        } else if (code == kFreshSlots) {
          flags.fresh_slots = number;
        } else if (code == kDrainSeconds) {
          flags.drain = std::chrono::seconds(number);
        } else if (code == kIdleTimeoutSeconds) {
          flags.idle_timeout = std::chrono::seconds(number);
        } else {
          flags.probe_timeout = std::chrono::milliseconds(number);
        }
        break;
      default:
        return "unknown or incomplete flag\n" + usage();
    }
  }
  if (optind != static_cast<int>(args.size())) {
    return "unexpected argument: " + args[static_cast<std::size_t>(optind)];
  }
  if (build && probe) {
    return "--build-engines and --probe exclude each other";
  }
  flags.mode = build ? Mode::kBuildEngines : probe ? Mode::kProbe : Mode::kServe;
  if (flags.mode == Mode::kProbe) {
    return flags;
  }
  if (flags.pipeline.slots == 0 || flags.fresh_slots > flags.pipeline.slots) {
    return "--slots must be at least 1 and not below --fresh-slots";
  }
  if (flags.idle_timeout.count() < 1) {
    return "--idle-timeout-seconds must be at least 1";
  }
  if (flags.pipeline.face_path != "P" && flags.pipeline.face_path != "F" &&
      flags.pipeline.face_path != "none") {
    return "--face-path must be P, F or none";
  }
  for (const auto& [name, value] :
       {std::pair<const char*, const std::string&>{"--config-dir", flags.pipeline.config_dir},
        {"--models-dir", flags.pipeline.models_dir},
        {"--engine-dir", flags.pipeline.engine_dir},
        {"--parser-lib", flags.pipeline.parser_lib},
        {"--detector-precision", flags.pipeline.detector_precision}}) {
    if (value.empty()) {
      return std::string(name) + " is required";
    }
  }
  if (flags.mode == Mode::kServe && flags.media_roots.empty()) {
    return "--media-root is required: the engine reads only from named folders";
  }
  return flags;
}

}  // namespace op::video_engine
