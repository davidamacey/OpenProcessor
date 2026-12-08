#include "core/window_builder.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace op::video_engine {

WindowBuilder::WindowBuilder(const v1::AnalyseRequest& request, Detectors detectors,
                             EventSink& sink, std::uint32_t max_shadow_tracking_age,
                             std::uint32_t expiry_frames)
    : detectors_(std::move(detectors)),
      sink_(sink),
      classes_(request.classes().begin(), request.classes().end()),
      want_faces_(request.want_faces()),
      schedule_(request.sample_every_s(), request.max_stills()),
      tracks_(expiry_frames, max_shadow_tracking_age) {}

bool WindowBuilder::wants_still(const FrameObs& frame) const {
  return !closed_ && schedule_.due(frame.t_s, frame.inferred);
}

bool WindowBuilder::wanted(const ObjectObs& o, std::string* class_name) const {
  if (o.detector == detectors_.faces_id) {
    *class_name = kFaceClass;
    return want_faces_;
  }
  if (o.detector != detectors_.objects_id || o.class_id < 0 ||
      static_cast<std::size_t>(o.class_id) >= detectors_.object_labels.size()) {
    return false;
  }
  *class_name = detectors_.object_labels[static_cast<std::size_t>(o.class_id)];
  return classes_.empty() ||
         std::find(classes_.begin(), classes_.end(), *class_name) != classes_.end();
}

v1::TrackedBox WindowBuilder::box_of(const ObjectObs& o, const std::string& class_name,
                                     std::uint32_t track_no, FrameSize size) const {
  v1::TrackedBox b;
  b.set_track_no(track_no);
  b.set_class_name(class_name);
  *b.mutable_box() = normalise_box(o.left, o.top, o.width, o.height, size);
  b.set_score(std::clamp(o.confidence, 0.0F, 1.0F));
  return b;
}

void WindowBuilder::add_frame(const FrameObs& frame, StillOutcome still, std::string jpeg) {
  if (closed_) {
    return;
  }
  ++frame_no_;
  last_t_s_ = frame.t_s;
  if (window_open_ && frame.t_s - window_.start_s >= kWindowMaxS) {
    close_window(false);
  }
  if (!window_open_) {
    open_window(frame.t_s);
  }
  Window& w = window_;
  w.end_s = frame.t_s;
  v1::WindowCounters& c = w.counters;
  c.set_frames_decoded(c.frames_decoded() + 1);
  c.set_frames_inferred(c.frames_inferred() + (frame.inferred ? 1 : 0));
  c.set_decode_errors(c.decode_errors() + frame.decode_errors);
  c.set_host_frame_bytes(c.host_frame_bytes() + frame.host_frame_bytes);

  // Tracked boxes first, so a face of face path P finds its person's number whatever the order
  // of the object list.
  struct Kept {
    const ObjectObs* obs;
    std::string class_name;
    std::uint32_t track_no;
  };
  std::vector<Kept> kept;
  kept.reserve(frame.objects.size());
  for (const ObjectObs& o : frame.objects) {
    std::string class_name;
    if (!wanted(o, &class_name)) {
      continue;
    }
    std::uint32_t track_no = 0;
    if (o.target_id != kUntracked) {
      Sighting s;
      s.target_id = o.target_id;
      s.class_name = class_name;
      s.t_s = frame.t_s;
      s.left = o.left;
      s.top = o.top;
      s.width = o.width;
      s.height = o.height;
      s.confidence = o.confidence;
      s.detected = frame.inferred && o.confidence > 0.0F;
      s.frame = frame.size;
      track_no = tracks_.observe(s, frame_no_);
    }
    kept.push_back(Kept{&o, std::move(class_name), track_no});
  }
  for (Kept& k : kept) {
    if (k.track_no == 0 && k.obs->parent_target_id != kUntracked) {
      k.track_no = tracks_.track_no_of(k.obs->parent_target_id).value_or(0);
    }
  }

  for (std::uint64_t id : frame.terminated) {
    if (auto ended = tracks_.end(id)) {
      w.tracks.push_back(std::move(*ended));
    }
  }
  end_tracks(tracks_.reap(frame_no_));

  if (still == StillOutcome::kSkipped) {
    schedule_.skipped(frame.t_s);
    c.set_stills_skipped(c.stills_skipped() + 1);
  } else if (still == StillOutcome::kEncoded) {
    schedule_.taken(frame.t_s);
    v1::Still s;
    s.set_t_s(frame.t_s);
    s.set_jpeg(std::move(jpeg));
    s.set_width(frame.size.width);
    s.set_height(frame.size.height);
    for (const Kept& k : kept) {
      v1::TrackedBox b = box_of(*k.obs, k.class_name, k.track_no, frame.size);
      if (k.obs->detector == detectors_.faces_id) {
        *s.add_faces() = std::move(b);
      } else {
        *s.add_objects() = std::move(b);
      }
    }
    c.set_stills(c.stills() + 1);
    sink_.on_still(std::move(s));
    if (c.stills() >= kWindowMaxStills) {
      close_window(false);
    }
  }
}

void WindowBuilder::end_tracks(std::vector<v1::TrackEnded> ended) {
  for (auto& e : ended) {
    window_.tracks.push_back(std::move(e));
  }
}

void WindowBuilder::open_window(double t_s) {
  Window w;
  w.no = next_window_no_++;
  w.start_s = t_s;
  w.end_s = t_s;
  window_ = std::move(w);
  window_open_ = true;
}

void WindowBuilder::close_window(bool done) {
  Window& w = window_;
  v1::WindowEnd end;
  end.set_window_no(w.no);
  end.set_start_s(w.start_s);
  end.set_end_s(w.end_s);
  for (auto& t : w.tracks) {
    *end.add_tracks() = std::move(t);
  }
  w.counters.set_decoder(decoder_);
  *end.mutable_counters() = std::move(w.counters);
  end.set_done(done);
  window_open_ = false;
  if (done) {
    closed_ = true;
  }
  sink_.on_window_end(std::move(end));
}

bool WindowBuilder::finish() {
  if (closed_) {
    return true;
  }
  if (frame_no_ == 0) {
    return false;
  }
  if (!window_open_) {
    open_window(last_t_s_);
  }
  end_tracks(tracks_.end_all());
  close_window(true);
  return true;
}

void WindowBuilder::refuse(v1::Refusal refusal) {
  if (closed_) {
    return;
  }
  closed_ = true;
  window_open_ = false;
  sink_.on_refusal(std::move(refusal));
}

// -- the recorded form ---------------------------------------------------------------------------

namespace {

using nlohmann::json;

json target(std::uint64_t id) { return id == kUntracked ? json(nullptr) : json(id); }

std::uint64_t target_from(const json& j) {
  return j.is_null() ? kUntracked : j.get<std::uint64_t>();
}

const char* still_word(StillOutcome s) {
  switch (s) {
    case StillOutcome::kEncoded:
      return "encoded";
    case StillOutcome::kSkipped:
      return "skipped";
    case StillOutcome::kNone:
      break;
  }
  return "none";
}

StillOutcome still_from(const std::string& word) {
  if (word == "encoded") {
    return StillOutcome::kEncoded;
  }
  if (word == "skipped") {
    return StillOutcome::kSkipped;
  }
  if (word == "none") {
    return StillOutcome::kNone;
  }
  throw std::invalid_argument("unknown still outcome: " + word);
}

}  // namespace

std::string to_json_line(const FrameRecord& r) {
  const FrameObs& f = r.frame;
  json objects = json::array();
  for (const ObjectObs& o : f.objects) {
    objects.push_back({{"id", target(o.target_id)},
                       {"parent", target(o.parent_target_id)},
                       {"gie", o.detector},
                       {"class", o.class_id},
                       {"ltwh", {o.left, o.top, o.width, o.height}},
                       {"conf", o.confidence}});
  }
  const json line = {{"ref", r.video_ref},
                     {"t", f.t_s},
                     {"w", f.size.width},
                     {"h", f.size.height},
                     {"inferred", f.inferred},
                     {"still", still_word(r.still)},
                     {"objects", objects},
                     {"terminated", f.terminated},
                     {"host_bytes", f.host_frame_bytes},
                     {"decode_errors", f.decode_errors}};
  return line.dump();
}

FrameRecord from_json_line(const std::string& line) {
  const json j = json::parse(line);
  FrameRecord r;
  r.video_ref = j.at("ref").get<std::string>();
  r.still = still_from(j.value("still", std::string("none")));
  FrameObs& f = r.frame;
  f.t_s = j.at("t").get<double>();
  f.size = FrameSize{j.at("w").get<std::uint32_t>(), j.at("h").get<std::uint32_t>()};
  f.inferred = j.at("inferred").get<bool>();
  f.host_frame_bytes = j.value("host_bytes", std::uint64_t{0});
  f.decode_errors = j.value("decode_errors", std::uint32_t{0});
  for (const json& o : j.value("objects", json::array())) {
    ObjectObs obs;
    obs.target_id = target_from(o.at("id"));
    obs.parent_target_id = target_from(o.value("parent", json(nullptr)));
    obs.detector = o.at("gie").get<int>();
    obs.class_id = o.at("class").get<int>();
    const auto& b = o.at("ltwh");
    obs.left = b.at(0).get<float>();
    obs.top = b.at(1).get<float>();
    obs.width = b.at(2).get<float>();
    obs.height = b.at(3).get<float>();
    obs.confidence = o.at("conf").get<float>();
    f.objects.push_back(obs);
  }
  for (const json& id : j.value("terminated", json::array())) {
    f.terminated.push_back(id.get<std::uint64_t>());
  }
  return r;
}

std::vector<FrameRecord> read_records(std::istream& in) {
  std::vector<FrameRecord> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    out.push_back(from_json_line(line));
  }
  return out;
}

}  // namespace op::video_engine
