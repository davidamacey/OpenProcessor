// One line of the batch CLI's output: a video's event with its path and still file. The path is a
// filename, which need not be UTF-8; nlohmann's dump() throws on invalid UTF-8 by default
// (error_handler_t::strict), and an exception out of the writer ended the run. `replace` writes
// U+FFFD for each bad byte (https://json.nlohmann.me/api/basic_json/dump/).
#pragma once

#include <cstddef>
#include <nlohmann/json.hpp>
#include <string>

namespace op::video_engine {

inline std::string event_line(const std::string& path, std::size_t index,
                              const std::string& event_json, const std::string& still_file) {
  const nlohmann::json line = {{"video", path},
                               {"ref", index},
                               {"event", nlohmann::json::parse(event_json)},
                               {"still_file", still_file}};
  return line.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

}  // namespace op::video_engine
