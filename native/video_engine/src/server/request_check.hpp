// What an AnalyseRequest must satisfy before it reaches a slot. The engine reads files from its
// read-only mounts only, and refuses anything else by name.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "core/events.hpp"

namespace op::video_engine {

// The reason the request is invalid, or nothing when it is fine. A path is checked lexically (an
// absolute path without `.` or `..` segments under one of `media_roots`); the mounts are read-only,
// so a link cannot be used to write.
[[nodiscard]] std::optional<std::string> check_request(const v1::AnalyseRequest& request,
                                                       const std::vector<std::string>& media_roots);

}  // namespace op::video_engine
