#include "core/tracker_capture.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace op::video_engine {

namespace {

using nlohmann::json;

json ltwh(float left, float top, float width, float height) {
  return json::array({left, top, width, height});
}

json target_json(const TargetSnapshot& t) {
  return {{"id", t.id},
          {"class", t.class_id},
          {"ltwh", ltwh(t.left, t.top, t.width, t.height)},
          {"conf", t.confidence},
          {"age", t.age},
          {"state", t.state},
          {"state_name", tracker_state_name(t.state)},
          {"visibility", t.visibility},
          {"frame", t.frame_num}};
}

json targets_json(const std::vector<TargetSnapshot>& targets) {
  json out = json::array();
  for (const TargetSnapshot& t : targets) {
    out.push_back(target_json(t));
  }
  return out;
}

}  // namespace

const char* tracker_state_name(int state) {
  switch (state) {
    case 0:
      return "empty";
    case 1:
      return "active";
    case 2:
      return "inactive";
    case 3:
      return "tentative";
    case 4:
      return "projected";
    case 5:
      return "quasi_active";
    default:
      return "unknown";
  }
}

std::string capture_line(const FrameRecord& record, const CaptureExtras& extras) {
  json line = json::parse(to_json_line(record));
  json& objects = line.at("objects");
  if (!extras.tracker_confidence.empty()) {
    if (extras.tracker_confidence.size() != objects.size()) {
      throw std::invalid_argument("tracker_confidence has " +
                                  std::to_string(extras.tracker_confidence.size()) +
                                  " values for " + std::to_string(objects.size()) + " objects");
    }
    for (std::size_t i = 0; i < objects.size(); ++i) {
      objects[i]["tracker_conf"] = extras.tracker_confidence[i];
    }
  }
  json detections = json::array();
  for (const TrackerInput& d : extras.detections) {
    detections.push_back({{"gie", d.detector},
                          {"class", d.class_id},
                          {"ltwh", ltwh(d.left, d.top, d.width, d.height)},
                          {"conf", d.confidence}});
  }
  line["detections"] = std::move(detections);
  line["shadow"] = targets_json(extras.shadow);
  line["terminated_info"] = targets_json(extras.terminated);
  return line.dump();
}

void InputStore::put(std::uint32_t slot, std::uint64_t pts_ns,
                     std::vector<TrackerInput> detections) {
  const std::lock_guard<std::mutex> lock(mu_);
  const Key key{slot, pts_ns};
  if (frames_.insert_or_assign(key, std::move(detections)).second) {
    order_.push_back(key);
  }
  while (frames_.size() > max_frames_ && !order_.empty()) {
    frames_.erase(order_.front());
    order_.pop_front();
  }
}

std::optional<std::vector<TrackerInput>> InputStore::take(std::uint32_t slot,
                                                          std::uint64_t pts_ns) {
  const std::lock_guard<std::mutex> lock(mu_);
  const auto it = frames_.find(Key{slot, pts_ns});
  if (it == frames_.end()) {
    return std::nullopt;
  }
  std::vector<TrackerInput> out = std::move(it->second);
  frames_.erase(it);
  // Frames are taken in the order they were put, so the key is at or near the front.
  order_.erase(std::find(order_.begin(), order_.end(), Key{slot, pts_ns}));
  return out;
}

std::size_t InputStore::size() const {
  const std::lock_guard<std::mutex> lock(mu_);
  return frames_.size();
}

}  // namespace op::video_engine
