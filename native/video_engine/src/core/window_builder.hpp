// One request's frames in, its events out: stills, window ends and the final window.
//
// The pipeline reads each frame of a slot into a FrameObs (pipeline/meta_reader.*), asks
// wants_still(), encodes the still when it is due, and hands the frame here. The same FrameObs is
// what `--record-meta` writes as one JSON line, so the tests replay recorded frames through this
// class with no GPU.
//
// Rules (L-VE1 card, step 2):
// - a window closes at kWindowMaxS of media or kWindowMaxStills stills, whichever comes first;
// - every still of a window is sent before that window's WindowEnd;
// - a track ended in a window is listed in that window's WindowEnd, once;
// - at end of stream every live track ends in the last window, which carries `done`.
#pragma once

#include <cstdint>
#include <istream>
#include <ostream>
#include <string>
#include <vector>

#include "core/box_math.hpp"
#include "core/events.hpp"
#include "core/still_schedule.hpp"
#include "core/track_state.hpp"

namespace op::video_engine {

// DeepStream's UNTRACKED_OBJECT_ID (nvdsmeta.h): a box the tracker gave no target id.
inline constexpr std::uint64_t kUntracked = 0xFFFFFFFFFFFFFFFFULL;

// One object of a frame, as the pipeline read it from the object meta.
struct ObjectObs {
  std::uint64_t target_id = kUntracked;
  // A face of face path P: its person's target id (the object meta's parent).
  std::uint64_t parent_target_id = kUntracked;
  int detector = 0;  // nvinfer gie-unique-id of the detector that made the box
  int class_id = -1;
  float left = 0.0F;  // displayed-frame pixels
  float top = 0.0F;
  float width = 0.0F;
  float height = 0.0F;
  float confidence = 0.0F;
};

// One frame of one slot at the end of the chain.
struct FrameObs {
  double t_s = 0.0;
  FrameSize size;         // the displayed frame (the converter already turned it)
  bool inferred = false;  // the detectors ran on this frame (not an interval frame)
  std::vector<ObjectObs> objects;
  std::vector<std::uint64_t> terminated;  // target ids the tracker ended at this frame
  std::uint64_t host_frame_bytes = 0;     // bytes of this frame held in host memory
  std::uint32_t decode_errors = 0;        // decoder errors reported since the previous frame
};

enum class StillOutcome : std::uint8_t { kNone, kEncoded, kSkipped };

// Which detector is which, and the object classes by id (from the labels file).
struct Detectors {
  int objects_id = 1;
  int faces_id = 2;
  std::vector<std::string> object_labels;
};

inline constexpr const char* kFaceClass = "face";

class WindowBuilder {
 public:
  // Throws std::invalid_argument when the expiry rule of TrackBook fails.
  WindowBuilder(const v1::AnalyseRequest& request, Detectors detectors, EventSink& sink,
                std::uint32_t max_shadow_tracking_age,
                std::uint32_t expiry_frames = kTrackExpiryFrames);

  // True when this frame should carry a still (the caller encodes it, then calls add_frame).
  [[nodiscard]] bool wants_still(const FrameObs& frame) const;

  // `jpeg` is the encoded still when `still` is kEncoded.
  void add_frame(const FrameObs& frame, StillOutcome still, std::string jpeg = {});

  // The decoder the slot's source picked (reported in every window's counters).
  void set_decoder(std::string decoder) { decoder_ = std::move(decoder); }

  // End of stream: ends every live track in the last window and sends it with `done`. Returns
  // false, sending nothing, when no frame was seen (the caller refuses the video instead).
  bool finish();

  // Sends the refusal; nothing follows it.
  void refuse(v1::Refusal refusal);

  [[nodiscard]] bool closed() const { return closed_; }
  [[nodiscard]] std::uint64_t frames_seen() const { return frame_no_; }

 private:
  struct Window {
    std::uint32_t no = 0;
    double start_s = 0.0;
    double end_s = 0.0;
    v1::WindowCounters counters;
    std::vector<v1::TrackEnded> tracks;
  };

  [[nodiscard]] bool wanted(const ObjectObs& o, std::string* class_name) const;
  void open_window(double t_s);
  void close_window(bool done);
  void end_tracks(std::vector<v1::TrackEnded> ended);
  v1::TrackedBox box_of(const ObjectObs& o, const std::string& class_name, std::uint32_t track_no,
                        FrameSize size) const;

  Detectors detectors_;
  EventSink& sink_;
  std::vector<std::string> classes_;  // empty: every class
  bool want_faces_;
  StillSchedule schedule_;
  TrackBook tracks_;
  std::string decoder_;
  Window window_;
  bool window_open_ = false;
  std::uint32_t next_window_no_ = 1;
  std::uint64_t frame_no_ = 0;
  double last_t_s_ = 0.0;
  bool closed_ = false;
};

// One recorded frame: the request it belongs to, the frame, and what the still step did.
struct FrameRecord {
  std::string video_ref;
  FrameObs frame;
  StillOutcome still = StillOutcome::kNone;
};

// One JSON line per frame (`--record-meta`), and its reader for the tests.
std::string to_json_line(const FrameRecord& record);
FrameRecord from_json_line(const std::string& line);
std::vector<FrameRecord> read_records(std::istream& in);

}  // namespace op::video_engine
