// The command line: defaults, repeated folders, and the refusals.
#include <gtest/gtest.h>

#include <sstream>

#include "server/flags.hpp"
#include "server/probe.hpp"
#include "server_fixture.hpp"

namespace {

using namespace op::video_engine;
using namespace op::video_engine::testing;

std::vector<std::string> serving_args(std::vector<std::string> extra = {}) {
  std::vector<std::string> args = {
      "video_engine",    "--media-root=/data/store", "--media-root",
      "/data/source",    "--config-dir=/c",          "--models-dir=/m",
      "--engine-dir=/e", "--parser-lib=/p.so",       "--detector-precision=fp16"};
  args.insert(args.end(), extra.begin(), extra.end());
  return args;
}

const Flags& flags_of(const std::variant<Flags, std::string>& parsed) {
  const auto* flags = std::get_if<Flags>(&parsed);
  EXPECT_NE(flags, nullptr) << (flags == nullptr ? std::get<std::string>(parsed) : "");
  static const Flags kEmpty;
  return flags != nullptr ? *flags : kEmpty;
}

std::string refusal_of(const std::variant<Flags, std::string>& parsed) {
  const auto* reason = std::get_if<std::string>(&parsed);
  EXPECT_NE(reason, nullptr) << "the command line was accepted";
  return reason != nullptr ? *reason : "";
}

TEST(Flags, ServeWithItsDefaults) {
  const Flags flags = flags_of(parse_flags(serving_args()));
  EXPECT_EQ(flags.mode, Mode::kServe);
  EXPECT_EQ(flags.listen, "0.0.0.0:50051");
  EXPECT_EQ(flags.metrics_listen, "0.0.0.0:8002");
  EXPECT_EQ(flags.pipeline.slots, 16U);
  EXPECT_EQ(flags.fresh_slots, 2U);
  EXPECT_EQ(flags.drain.count(), 30);
  EXPECT_EQ(flags.idle_timeout.count(), 600);
  ASSERT_EQ(flags.media_roots.size(), 2U);
  EXPECT_EQ(flags.media_roots[1], "/data/source");
  EXPECT_EQ(flags.pipeline.detector_precision, "fp16");
}

TEST(Flags, TheFacePathIsFPOrNoneAndDefaultsToTheFacePrimaryRv6Chose) {
  EXPECT_EQ(flags_of(parse_flags(serving_args())).pipeline.face_path, "F");
  EXPECT_EQ(flags_of(parse_flags(serving_args({"--face-path=P"}))).pipeline.face_path, "P");
  EXPECT_EQ(flags_of(parse_flags(serving_args({"--face-path=none"}))).pipeline.face_path, "none");
  EXPECT_NE(refusal_of(parse_flags(serving_args({"--face-path=X"}))).find("--face-path"),
            std::string::npos);
}

TEST(Flags, TheNumbersAreRead) {
  const Flags flags =
      flags_of(parse_flags(serving_args({"--slots=8", "--fresh-slots", "1", "--drain-seconds=5"})));
  EXPECT_EQ(flags.pipeline.slots, 8U);
  EXPECT_EQ(flags.fresh_slots, 1U);
  EXPECT_EQ(flags.drain.count(), 5);
}

TEST(Flags, TheIdleTimeoutIsReadAndAtLeastOneSecond) {
  EXPECT_EQ(flags_of(parse_flags(serving_args({"--idle-timeout-seconds=90"}))).idle_timeout.count(),
            90);
  EXPECT_NE(refusal_of(parse_flags(serving_args({"--idle-timeout-seconds=0"})))
                .find("--idle-timeout-seconds"),
            std::string::npos);
}

TEST(Flags, BuildEnginesNeedsNoMediaRoot) {
  const Flags flags =
      flags_of(parse_flags({"video_engine", "--build-engines", "--config-dir=/c", "--models-dir=/m",
                            "--engine-dir=/e", "--parser-lib=/p.so", "--detector-precision=fp16"}));
  EXPECT_EQ(flags.mode, Mode::kBuildEngines);
}

TEST(Flags, ProbeNeedsOnlyAnAddress) {
  const Flags flags = flags_of(parse_flags(
      {"video_engine", "--probe", "--probe-address=127.0.0.1:1", "--probe-timeout-ms=500"}));
  EXPECT_EQ(flags.mode, Mode::kProbe);
  EXPECT_EQ(flags.probe_address, "127.0.0.1:1");
  EXPECT_EQ(flags.probe_timeout.count(), 500);
}

TEST(Flags, ServeWithoutAMediaRootIsRefused) {
  EXPECT_NE(refusal_of(
                parse_flags({"video_engine", "--config-dir=/c", "--models-dir=/m",
                             "--engine-dir=/e", "--parser-lib=/p.so", "--detector-precision=fp16"}))
                .find("--media-root"),
            std::string::npos);
}

TEST(Flags, ABadShapeIsRefusedByName) {
  EXPECT_FALSE(refusal_of(parse_flags(serving_args({"--slots=abc"}))).empty());
  EXPECT_FALSE(refusal_of(parse_flags(serving_args({"--slots=0"}))).empty());
  EXPECT_FALSE(refusal_of(parse_flags(serving_args({"--slots=2", "--fresh-slots=3"}))).empty());
  EXPECT_FALSE(refusal_of(parse_flags(serving_args({"--no-such-flag"}))).empty());
  EXPECT_FALSE(refusal_of(parse_flags(serving_args({"stray"}))).empty());
  EXPECT_FALSE(refusal_of(parse_flags(serving_args({"--probe", "--build-engines"}))).empty());
  EXPECT_NE(refusal_of(parse_flags({"video_engine", "--media-root=/d"})).find("--config-dir"),
            std::string::npos);
}

TEST(Probe, ExitsZeroOnlyWhenTheEngineIsReady) {
  ServerFixture fixture;
  const std::string address = "127.0.0.1:" + std::to_string(fixture.server->port());
  std::ostringstream out;
  EXPECT_EQ(probe_engine(address, 3s, out), 0) << out.str();
  EngineFacts facts = ready_facts();
  facts.models[0].engine_built = false;
  fixture.pipeline.set_facts(facts);
  EXPECT_EQ(probe_engine(address, 3s, out), 1);
  EXPECT_NE(out.str().find("engine not built: detector"), std::string::npos) << out.str();
}

TEST(Probe, ExitsOneWhenNothingListensWithinTheTimeout) {
  std::ostringstream out;
  EXPECT_EQ(probe_engine("127.0.0.1:1", 500ms, out), 1);
  EXPECT_NE(out.str().find("not reachable"), std::string::npos);
}

}  // namespace
