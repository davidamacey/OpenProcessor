#include "pipeline/loop_shutdown.hpp"

namespace op::video_engine {

void end_loop_thread(LoopHandle& loop) {
  loop.request_stop();
  loop.end_loop();
  loop.join();
}

}  // namespace op::video_engine
