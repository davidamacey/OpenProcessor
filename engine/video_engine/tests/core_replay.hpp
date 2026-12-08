// Test helpers: a sink that records every event in order, and a replay of recorded frames.
#pragma once

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/events.hpp"
#include "core/window_builder.hpp"

namespace op::video_engine::testing {

class RecordingSink : public EventSink {
 public:
  void on_still(v1::Still still) override { *push().mutable_still() = std::move(still); }
  void on_window_end(v1::WindowEnd window) override {
    *push().mutable_window_end() = std::move(window);
  }
  void on_refusal(v1::Refusal refusal) override { *push().mutable_refusal() = std::move(refusal); }

  std::vector<v1::AnalyseEvent> events;

  [[nodiscard]] std::vector<v1::WindowEnd> windows() const {
    std::vector<v1::WindowEnd> out;
    for (const auto& e : events) {
      if (e.has_window_end()) {
        out.push_back(e.window_end());
      }
    }
    return out;
  }

  [[nodiscard]] std::vector<v1::Still> stills() const {
    std::vector<v1::Still> out;
    for (const auto& e : events) {
      if (e.has_still()) {
        out.push_back(e.still());
      }
    }
    return out;
  }

 private:
  v1::AnalyseEvent& push() { return events.emplace_back(); }
};

inline std::vector<FrameRecord> fixture(const std::string& name) {
  std::ifstream in(std::string(OP_VE_FIXTURES) + "/" + name);
  if (!in) {
    throw std::runtime_error("missing fixture " + name);
  }
  return read_records(in);
}

// Plays frames through the builder as the pipeline does: a still where the builder wants one
// (a recorded "skipped" stays skipped), then end of stream.
inline void replay(const std::vector<FrameRecord>& records, WindowBuilder& builder,
                   bool finish = true) {
  for (const auto& r : records) {
    if (r.still == StillOutcome::kSkipped && builder.wants_still(r.frame)) {
      builder.add_frame(r.frame, StillOutcome::kSkipped);
    } else if (builder.wants_still(r.frame)) {
      builder.add_frame(r.frame, StillOutcome::kEncoded, "jpeg");
    } else {
      builder.add_frame(r.frame, StillOutcome::kNone);
    }
  }
  if (finish) {
    builder.finish();
  }
}

inline Detectors coco_detectors() {
  Detectors d;
  d.object_labels.assign(80, "other");
  d.object_labels[0] = "person";
  d.object_labels[2] = "car";
  d.object_labels[16] = "dog";
  return d;
}

inline v1::AnalyseRequest request(double every_s, std::uint32_t max_stills = 0,
                                  bool want_faces = true) {
  v1::AnalyseRequest r;
  r.set_video_ref("clip");
  r.set_sample_every_s(every_s);
  r.set_max_stills(max_stills);
  r.set_want_faces(want_faces);
  return r;
}

// Frames every `step_s` seconds up to `end_s`, every one inferred, with no object.
inline std::vector<FrameRecord> plain_frames(double step_s, double end_s) {
  std::vector<FrameRecord> out;
  for (int i = 0; i * step_s <= end_s + 1e-9; ++i) {
    FrameRecord r;
    r.video_ref = "plain";
    r.frame.t_s = i * step_s;
    r.frame.size = FrameSize{1920, 1080};
    r.frame.inferred = true;
    out.push_back(r);
  }
  return out;
}

inline constexpr std::uint32_t kShadowAge = 30;

}  // namespace op::video_engine::testing
