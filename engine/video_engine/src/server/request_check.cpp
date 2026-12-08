#include "server/request_check.hpp"

#include <cmath>
#include <cstddef>

namespace op::video_engine {

namespace {

constexpr std::size_t kMaxRefBytes = 256;
constexpr std::size_t kMaxPathBytes = 4096;

bool has_dot_segment(const std::string& path) {
  std::size_t start = 1;
  while (start <= path.size()) {
    std::size_t end = path.find('/', start);
    if (end == std::string::npos) {
      end = path.size();
    }
    const std::string segment = path.substr(start, end - start);
    if (segment == "." || segment == ".." || (segment.empty() && end != path.size())) {
      return true;
    }
    start = end + 1;
  }
  return false;
}

bool under(const std::string& path, const std::string& root) {
  std::string folder = root;
  while (folder.size() > 1 && folder.back() == '/') {
    folder.pop_back();
  }
  return path.size() > folder.size() && path.compare(0, folder.size(), folder) == 0 &&
         path[folder.size()] == '/';
}

bool non_negative(double value) { return std::isfinite(value) && value >= 0.0; }

}  // namespace

std::optional<std::string> check_request(const v1::AnalyseRequest& request,
                                         const std::vector<std::string>& media_roots) {
  if (request.video_ref().empty() || request.video_ref().size() > kMaxRefBytes) {
    return "video_ref must be 1 to 256 bytes";
  }
  const std::string& path = request.path();
  if (path.empty() || path.size() > kMaxPathBytes || path.front() != '/' ||
      path.find('\0') != std::string::npos || has_dot_segment(path)) {
    return "path must be an absolute, normalised container path";
  }
  bool inside = false;
  for (const std::string& root : media_roots) {
    inside = inside || under(path, root);
  }
  if (!inside) {
    return "path is not under a media mount of the engine";
  }
  if (!non_negative(request.start_s()) || !non_negative(request.duration_s()) ||
      !non_negative(request.frame_rate())) {
    return "start_s, duration_s and frame_rate must be finite and not negative";
  }
  if (!std::isfinite(request.sample_every_s()) || request.sample_every_s() <= 0.0) {
    return "sample_every_s must be finite and above 0";
  }
  const int rotation = request.rotation_deg();
  if (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270) {
    return "rotation_deg must be 0, 90, 180 or 270";
  }
  return std::nullopt;
}

}  // namespace op::video_engine
