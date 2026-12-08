// How a Service Maker pipeline's loop thread is ended before the pipeline is destroyed.
//
// deepstream::Pipeline::start() runs the GLib main loop on a std::thread member. Pipeline::stop()
// only sends EOS and returns; Pipeline::wait() is what joins that thread (and sets the pipeline to
// NULL). The destructor does neither, and destroying a std::thread that is still joinable calls
// std::terminate (https://en.cppreference.com/w/cpp/thread/thread/~thread), which printed
// "terminate called without an active exception" at the end of every run.
#pragma once

namespace op::video_engine {

class LoopHandle {
 public:
  LoopHandle() = default;
  LoopHandle(const LoopHandle&) = delete;
  LoopHandle& operator=(const LoopHandle&) = delete;
  LoopHandle(LoopHandle&&) = delete;
  LoopHandle& operator=(LoopHandle&&) = delete;
  virtual ~LoopHandle() = default;

  // Asks the chain to end (Pipeline::stop: EOS into the chain).
  virtual void request_stop() = 0;
  // Ends the loop without relying on that EOS reaching the sink: with no slot linked it may not.
  virtual void end_loop() = 0;
  // Blocks until the loop thread has been joined (Pipeline::wait).
  virtual void join() = 0;
};

// Stops, ends and joins, in that order; afterwards the pipeline may be destroyed.
void end_loop_thread(LoopHandle& loop);

}  // namespace op::video_engine
