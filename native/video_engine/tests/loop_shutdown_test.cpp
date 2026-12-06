// The loop thread's shutdown order (no GPU, no DeepStream). FakeLoop copies what Service Maker's
// Pipeline does: a std::thread running until the loop is quit, a stop() that only requests EOS,
// a wait() that joins, and a destructor that does not join.
#include "pipeline/loop_shutdown.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <string>
#include <thread>

namespace op::video_engine {
namespace {

class FakeLoop final : public LoopHandle {
 public:
  FakeLoop()
      : thread_([this] {
          while (!quit_.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
        }) {}
  ~FakeLoop() override = default;  // like deepstream::Pipeline: a joinable thread_ terminates

  void request_stop() override { calls += "stop,"; }  // EOS that never reaches the sink
  void end_loop() override {
    calls += "end,";
    quit_.store(true);
  }
  void join() override {
    calls += "join";
    thread_.join();
  }

  std::string calls;

 private:
  std::atomic<bool> quit_{false};
  std::thread thread_;
};

TEST(LoopShutdown, AThreadLeftJoinableTerminatesTheProcess) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        FakeLoop loop;
        loop.request_stop();
        loop.end_loop();
      },
      "");
}

TEST(LoopShutdown, EndingTheLoopThreadLetsThePipelineBeDestroyed) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        {
          FakeLoop loop;
          end_loop_thread(loop);
        }
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(LoopShutdown, TheLoopIsStoppedThenEndedThenJoined) {
  FakeLoop loop;
  end_loop_thread(loop);
  EXPECT_EQ(loop.calls, "stop,end,join");
}

}  // namespace
}  // namespace op::video_engine
