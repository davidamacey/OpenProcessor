// The tracker capture: per frame, the detections that enter the tracker and what the tracker made
// of them (its targets, the targets it holds in shadow mode, the targets it ended), written by the
// batch CLI's `--capture-tracker` as one JSON line per frame.
//
// The line is the `--record-meta` line (core/window_builder.hpp, FrameRecord) with these keys
// added:
//   "detections":      [{"gie", "class", "ltwh", "conf"}]  boxes entering the tracker
//   objects[i]["tracker_conf"]                             the tracker's own confidence of target i
//   "shadow":          [target]                            targets tracked in shadow mode
//   (INACTIVE) "terminated_info": [target]                            the last record of each ended
//   target
// where target is {"id", "class", "ltwh", "conf", "age", "state", "state_name", "visibility",
// "frame"}. A reader of the plain form (the core's replay, gpu_track's replay tests) ignores the
// added keys.
//
// The tracker's output is private by the DeepStream licence (docs/research/video_engine.md,
// Licence): a capture goes under artifacts_local/native_runtime/tracker_capture/, never into the
// tracked tree.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/window_builder.hpp"

namespace op::video_engine {

// One detection as it enters the tracker, in displayed-frame pixels.
struct TrackerInput {
  int detector = 0;  // nvinfer gie-unique-id
  int class_id = -1;
  float left = 0.0F;
  float top = 0.0F;
  float width = 0.0F;
  float height = 0.0F;
  float confidence = 0.0F;
};

// One record of a target the tracker lists in its miscellaneous data (nvds_tracker_meta.h,
// NvDsTargetMiscDataFrame).
struct TargetSnapshot {
  std::uint64_t id = 0;
  int class_id = -1;
  float left = 0.0F;
  float top = 0.0F;
  float width = 0.0F;
  float height = 0.0F;
  float confidence = 0.0F;
  std::uint32_t age = 0;
  int state = -1;  // TRACKER_STATE of nvds_tracker_meta.h
  float visibility = 0.0F;
  std::uint32_t frame_num = 0;
};

// TRACKER_STATE's names: EMPTY 0, ACTIVE 1, INACTIVE 2, TENTATIVE 3, PROJECTED 4, QUASIACTIVE 5;
// "unknown" for any other value.
const char* tracker_state_name(int state);

struct CaptureExtras {
  std::vector<TrackerInput> detections;
  // One per object of the record, in order; empty when the tracker's confidences were not read.
  std::vector<float> tracker_confidence;
  std::vector<TargetSnapshot> shadow;
  std::vector<TargetSnapshot> terminated;
};

// Throws std::invalid_argument when `tracker_confidence` is neither empty nor one per object.
std::string capture_line(const FrameRecord& record, const CaptureExtras& extras);

// The detections seen at the tracker's input, kept until the frame reaches the end of the chain.
// A frame is found by its slot and its buffer PTS; the oldest entries go first when a frame is
// never taken (a cancelled slot), so the store cannot grow without bound.
class InputStore {
 public:
  explicit InputStore(std::size_t max_frames) : max_frames_(max_frames) {}

  void put(std::uint32_t slot, std::uint64_t pts_ns, std::vector<TrackerInput> detections);
  // The detections of the frame, once; empty when the frame is unknown.
  std::optional<std::vector<TrackerInput>> take(std::uint32_t slot, std::uint64_t pts_ns);
  [[nodiscard]] std::size_t size() const;

 private:
  using Key = std::pair<std::uint32_t, std::uint64_t>;

  std::size_t max_frames_;
  mutable std::mutex mu_;
  std::map<Key, std::vector<TrackerInput>> frames_;
  std::deque<Key> order_;
};

}  // namespace op::video_engine
