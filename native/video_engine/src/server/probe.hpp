// `video_engine --probe`: the container healthcheck. Asks a running engine's Status.
#pragma once

#include <chrono>
#include <ostream>
#include <string>

namespace op::video_engine {

// 0 when the engine at `address` answers Status within `timeout` and says it is ready; 1
// otherwise, with the reason written to `out`.
[[nodiscard]] int probe_engine(const std::string& address, std::chrono::milliseconds timeout,
                               std::ostream& out);

}  // namespace op::video_engine
