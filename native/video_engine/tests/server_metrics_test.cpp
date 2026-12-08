// The Prometheus series: names, types and values as the text exposition writes them.
#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <prometheus/text_serializer.h>
#include <sys/socket.h>
#include <unistd.h>

#include "fake_pipeline.hpp"
#include "server/metrics.hpp"

namespace {

using namespace op::video_engine;
using namespace op::video_engine::testing;

std::string text_of(const PipelineStats& stats, const ServiceCounts& counts = {}) {
  return prometheus::TextSerializer().Serialize(metric_families(stats, counts));
}

ServiceCounts no_counts() { return {}; }

bool has_line(const std::string& text, const std::string& line) {
  return text.find("\n" + line + "\n") != std::string::npos ||
         text.compare(0, line.size() + 1, line + "\n") == 0;
}

TEST(Metrics, ExportsTheSeriesTheInterfaceNames) {
  PipelineStats stats;
  stats.slots_busy = 3;
  stats.frames_decoded = 1000;
  stats.frames_inferred = 500;
  stats.stills = 40;
  stats.decode_errors = 2;
  stats.host_frame_bytes = 0;
  stats.media_seconds = 61.5;
  stats.windows = 7;
  stats.refusals[v1::VIDEO_CODEC] = 4;
  const std::string text = text_of(stats, ServiceCounts{5, 2});
  EXPECT_TRUE(has_line(text, "op_video_engine_frames_decoded_total 1000")) << text;
  EXPECT_TRUE(has_line(text, "op_video_engine_frames_inferred_total 500"));
  EXPECT_TRUE(has_line(text, "op_video_engine_stills_total 40"));
  EXPECT_TRUE(has_line(text, "op_video_engine_decode_errors_total 2"));
  EXPECT_TRUE(has_line(text, "op_video_engine_host_frame_bytes_total 0"));
  EXPECT_TRUE(has_line(text, "op_video_engine_media_seconds_total 61.5"));
  EXPECT_TRUE(has_line(text, "op_video_engine_windows_total 7"));
  EXPECT_TRUE(has_line(text, "op_video_engine_slots_busy 3"));
  EXPECT_TRUE(has_line(text, "op_video_engine_slots_held 5"));
  EXPECT_TRUE(has_line(text, "op_video_engine_idle_releases_total 2"));
  EXPECT_NE(text.find("# TYPE op_video_engine_slots_held gauge"), std::string::npos);
  EXPECT_NE(text.find("# TYPE op_video_engine_slots_busy gauge"), std::string::npos);
  EXPECT_NE(text.find("# TYPE op_video_engine_stills_total counter"), std::string::npos);
}

TEST(Metrics, EveryRefusalCodeIsASeriesFromTheStart) {
  const std::string text = text_of(PipelineStats{});
  for (const char* code :
       {"VIDEO_UNREADABLE", "VIDEO_CODEC", "VIDEO_TOO_LONG", "VIDEO_TOO_LARGE", "VIDEO_CORRUPT"}) {
    EXPECT_TRUE(
        has_line(text, std::string("op_video_engine_refusals_total{code=\"") + code + "\"} 0"))
        << code << "\n"
        << text;
  }
  EXPECT_EQ(text.find("UNSPECIFIED"), std::string::npos);
}

TEST(Metrics, ARefusalCountShowsUnderItsCode) {
  PipelineStats stats;
  stats.refusals[v1::VIDEO_UNREADABLE] = 9;
  EXPECT_TRUE(
      has_line(text_of(stats), "op_video_engine_refusals_total{code=\"VIDEO_UNREADABLE\"} 9"));
}

TEST(Metrics, TheCollectableReadsThePipelineAtEachScrape) {
  FakePipeline pipeline;
  const PipelineCollectable collectable(pipeline, no_counts);
  PipelineStats stats;
  stats.windows = 1;
  pipeline.set_stats(stats);
  EXPECT_TRUE(has_line(prometheus::TextSerializer().Serialize(collectable.Collect()),
                       "op_video_engine_windows_total 1"));
  stats.windows = 2;
  pipeline.set_stats(stats);
  EXPECT_TRUE(has_line(prometheus::TextSerializer().Serialize(collectable.Collect()),
                       "op_video_engine_windows_total 2"));
}

// A free loopback port: bind to 0, read the number, close.
int free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t length = sizeof(address);
  EXPECT_EQ(::bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)), 0);
  EXPECT_EQ(::getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length), 0);
  ::close(fd);
  return ntohs(address.sin_port);
}

std::string http_get(int port, const std::string& path) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  timeval limit{5, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(static_cast<std::uint16_t>(port));
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  std::string reply;
  if (::connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0) {
    const std::string request = "GET " + path + " HTTP/1.0\r\n\r\n";
    EXPECT_GT(::send(fd, request.data(), request.size(), 0), 0);
    char buffer[4096];
    ssize_t got = 0;
    while ((got = ::recv(fd, buffer, sizeof(buffer), 0)) > 0) {
      reply.append(buffer, static_cast<std::size_t>(got));
    }
  }
  ::close(fd);
  return reply;
}

TEST(Metrics, TheEndpointServesTheSeriesOverHttp) {
  FakePipeline pipeline;
  PipelineStats stats;
  stats.stills = 12;
  pipeline.set_stats(stats);
  const int port = free_port();
  const MetricsEndpoint endpoint(pipeline, no_counts, "127.0.0.1:" + std::to_string(port));
  const std::string reply = http_get(port, "/metrics");
  EXPECT_NE(reply.find("200 OK"), std::string::npos) << reply;
  EXPECT_TRUE(has_line(reply, "op_video_engine_stills_total 12")) << reply;
}

TEST(Metrics, ATakenPortFailsTheStart) {
  FakePipeline pipeline;
  const int port = free_port();
  const MetricsEndpoint first(pipeline, no_counts, "127.0.0.1:" + std::to_string(port));
  EXPECT_ANY_THROW(MetricsEndpoint(pipeline, no_counts, "127.0.0.1:" + std::to_string(port)));
}

}  // namespace
