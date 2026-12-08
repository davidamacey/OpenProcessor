// The batch CLI's exit paths without the GPU: the feeder thread must be joined when the drain
// throws, and a video path that is not UTF-8 must not throw out of the writer.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>

#include "cli/event_line.hpp"
#include "cli/feed_and_drain.hpp"

namespace op::video_engine {
namespace {

using std::chrono::seconds;

// A feeder that waits for slots the way the batch CLI's does: interruptible by its stop token, and
// bounded, so a feeder that never sees the stop shows as a long join and not a hang.
struct WaitingFeeder {
  std::atomic<bool> saw_stop{false};
  void operator()(const std::stop_token& stop) {
    std::mutex mu;
    std::condition_variable_any cv;
    std::unique_lock<std::mutex> lock(mu);
    cv.wait_for(lock, stop, seconds(30), [] { return false; });
    saw_stop = stop.stop_requested();
  }
};

TEST(BatchFeed, ADrainThatThrowsLeavesAJoinableThreadThatTerminatesTheProcess) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  // The shape the CLI had: a std::thread joined after the drain, so an exception skips the join.
  EXPECT_DEATH(
      {
        try {
          std::thread feeder([] { std::this_thread::sleep_for(std::chrono::milliseconds(200)); });
          throw std::runtime_error("the writer failed");
        } catch (const std::exception&) {
          std::_Exit(0);
        }
      },
      "");
}

TEST(BatchFeed, ADrainThatThrowsStopsAndJoinsTheFeederAndTheExceptionReachesTheCaller) {
  WaitingFeeder feeder;
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_THROW(feed_and_drain([&](const std::stop_token& stop) { feeder(stop); },
                              []() -> bool { throw std::runtime_error("the writer failed"); }),
               std::runtime_error);
  EXPECT_TRUE(feeder.saw_stop);
  EXPECT_LT(std::chrono::steady_clock::now() - t0, seconds(10));
}

TEST(BatchFeed, ADrainThatReturnsGivesItsResultAfterTheFeederEnded) {
  std::atomic<bool> fed{false};
  const bool finished =
      feed_and_drain([&](const std::stop_token&) { fed = true; }, [] { return true; });
  EXPECT_TRUE(finished);
  EXPECT_TRUE(fed);
}

TEST(BatchEventLine, APathThatIsNotUtf8IsWrittenWithReplacementCharacters) {
  const std::string path = "/data/clip_\xff\xfe.mp4";
  // The default handler throws: this is what ended a run.
  const nlohmann::json plain = {{"video", path}};
  EXPECT_THROW((void)plain.dump(), nlohmann::json::type_error);
  const std::string line = event_line(path, 3, R"({"still":{"t_s":1.5}})", "");
  const nlohmann::json parsed = nlohmann::json::parse(line);
  EXPECT_EQ(parsed["video"], "/data/clip_\xef\xbf\xbd\xef\xbf\xbd.mp4");
  EXPECT_EQ(parsed["ref"], 3);
  EXPECT_EQ(parsed["event"]["still"]["t_s"], 1.5);
}

}  // namespace
}  // namespace op::video_engine
