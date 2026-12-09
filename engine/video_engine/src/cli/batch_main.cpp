// video_engine_batch: the engine over a list of files, without the server. The instrument of the
// gate's engine rows and of run RV6.
//
//   video_engine_batch --list videos.tsv --objects-config objects.txt --tracker-config tracker.yml
//     [--faces-config faces.txt --face-path P|F] [--mux-config mux.txt] [--slots 16] [--batch N]
//     [--gpu 0] [--sample-every 1] [--max-stills 3600] [--classes person,car] [--no-faces]
//     [--out events.jsonl] [--stills-dir DIR] [--record-meta frames.jsonl]
//     [--capture-tracker capture.jsonl] [--deadline-s 21600]
//   video_engine_batch --build-engines --objects-config ... (builds missing engines, then exits)
//
// Instead of --objects-config and --faces-config, the detectors' configs can be rendered from the
// model manifest and the templates in configs/ (as the service does at start):
//   --manifest pytorch_models/video/manifest.json --configs-dir configs --engine-dir DIR
//   --parser-lib lib/libop_video_parsers.so [--precision fp16|int8] [--interval N]
//
// The list is TSV: path, clockwise rotation in degrees, start second (the last two optional).
// Out: one JSON line per AnalyseEvent ({"video", "ref", "event", "still_file"}; the JPEG bytes go
// to --stills-dir and the line names the file), then one run summary line. --record-meta writes
// every frame as the core sees it, the form the core's tests replay. --capture-tracker writes the
// same line with the tracker's input and lists added (core/tracker_capture.hpp); the tracker config
// must switch on outputTerminatedTracks and outputShadowTracks, and the file is private by the
// DeepStream licence (artifacts_local/native_runtime/tracker_capture/, never committed). Exit 0
// when every video ended (done or refused), 1 on a start failure or the deadline, 2 on bad flags.
#include <google/protobuf/util/json_util.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stop_token>
#include <string>
#include <vector>

#include "cli/event_line.hpp"
#include "cli/feed_and_drain.hpp"
#include "pipeline/pipeline.hpp"

namespace op::video_engine {
namespace {

using Clock = std::chrono::steady_clock;

struct Args {
  PipelineOptions pipeline;
  std::string list;
  std::string out = "/dev/stdout";
  std::string stills_dir;
  std::string record_meta;
  std::string capture_tracker;
  double sample_every_s = 1.0;
  std::uint32_t max_stills = 3600;
  std::vector<std::string> classes;
  bool want_faces = true;
  bool build_engines = false;
  long deadline_s = 6L * 3600;
  EngineConfigRequest render;  // used when --manifest is given
  std::string face_path_word;
};

struct Video {
  std::string path;
  int rotation_deg = 0;
  double start_s = 0.0;
};

void usage() {
  std::cerr << "usage: video_engine_batch --list f.tsv --objects-config f --tracker-config f\n"
               "  [--faces-config f --face-path P|F] [--mux-config f] [--slots K] [--batch N]\n"
               "  [--gpu N] [--sample-every S] [--max-stills N] [--classes a,b] [--no-faces]\n"
               "  [--out f] [--stills-dir d] [--record-meta f] [--capture-tracker f]\n"
               "  [--deadline-s S] [--build-engines]\n"
               "  or, for the detectors' configs: --manifest f --configs-dir d --engine-dir d\n"
               "  --parser-lib f [--precision fp16|int8] [--interval N]\n";
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::istringstream in(s);
  std::string item;
  while (std::getline(in, item, sep)) {
    if (!item.empty()) {
      out.push_back(item);
    }
  }
  return out;
}

bool parse(int argc, char** argv, Args* a) {
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument(flag + " needs a value");
      }
      return argv[++i];
    };
    if (flag == "--list") {
      a->list = value();
    } else if (flag == "--objects-config") {
      a->pipeline.objects_config = value();
    } else if (flag == "--faces-config") {
      a->pipeline.faces_config = value();
    } else if (flag == "--face-path") {
      const std::string p = value();
      if (p != "P" && p != "F") {
        throw std::invalid_argument("--face-path is P or F");
      }
      a->pipeline.face_path = p == "P" ? FacePath::kSecondary : FacePath::kPrimary;
      a->face_path_word = p;
    } else if (flag == "--manifest") {
      a->render.manifest = value();
    } else if (flag == "--configs-dir") {
      a->render.configs_dir = value();
    } else if (flag == "--engine-dir") {
      a->render.engine_dir = value();
    } else if (flag == "--parser-lib") {
      a->render.parser_lib = value();
    } else if (flag == "--precision") {
      a->render.precision = value();
    } else if (flag == "--interval") {
      a->render.interval = std::stoi(value());
    } else if (flag == "--tracker-config") {
      a->pipeline.tracker_config = value();
    } else if (flag == "--mux-config") {
      a->pipeline.mux_config = value();
    } else if (flag == "--slots") {
      a->pipeline.slots = static_cast<std::uint32_t>(std::stoul(value()));
    } else if (flag == "--batch") {
      a->pipeline.batch = static_cast<std::uint32_t>(std::stoul(value()));
    } else if (flag == "--gpu") {
      a->pipeline.gpu_id = std::stoi(value());
    } else if (flag == "--sample-every") {
      a->sample_every_s = std::stod(value());
    } else if (flag == "--max-stills") {
      a->max_stills = static_cast<std::uint32_t>(std::stoul(value()));
    } else if (flag == "--classes") {
      a->classes = split(value(), ',');
    } else if (flag == "--no-faces") {
      a->want_faces = false;
    } else if (flag == "--out") {
      a->out = value();
    } else if (flag == "--stills-dir") {
      a->stills_dir = value();
    } else if (flag == "--record-meta") {
      a->record_meta = value();
    } else if (flag == "--capture-tracker") {
      a->capture_tracker = value();
    } else if (flag == "--deadline-s") {
      a->deadline_s = std::stol(value());
    } else if (flag == "--build-engines") {
      a->build_engines = true;
    } else {
      throw std::invalid_argument("unknown flag " + flag);
    }
  }
  if (!a->render.manifest.empty()) {
    if (a->render.configs_dir.empty() || a->render.engine_dir.empty() ||
        a->render.parser_lib.empty()) {
      throw std::invalid_argument("--manifest needs --configs-dir, --engine-dir and --parser-lib");
    }
  } else {
    if (a->pipeline.face_path != FacePath::kNone && a->pipeline.faces_config.empty()) {
      throw std::invalid_argument("--face-path needs --faces-config");
    }
    if (a->pipeline.objects_config.empty()) {
      throw std::invalid_argument("--objects-config or --manifest is required");
    }
  }
  if (a->pipeline.tracker_config.empty()) {
    throw std::invalid_argument("--tracker-config is required");
  }
  if (!a->build_engines && a->list.empty()) {
    throw std::invalid_argument("--list is required");
  }
  return true;
}

std::vector<Video> read_list(const std::string& path) {
  std::vector<Video> out;
  std::ifstream in(path);
  if (!in) {
    throw std::invalid_argument("cannot read " + path);
  }
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream row(line);
    Video v;
    std::string rotation;
    std::string start;
    std::getline(row, v.path, '\t');
    if (std::getline(row, rotation, '\t') && !rotation.empty()) {
      v.rotation_deg = std::stoi(rotation);
    }
    if (std::getline(row, start, '\t') && !start.empty()) {
      v.start_s = std::stod(start);
    }
    out.push_back(v);
  }
  return out;
}

// Events of every video, queued by the pipeline's sinks and written by one writer thread, which
// also tells the pipeline each window was delivered (a sink must not call back into it).
class Writer {
 public:
  Writer(DeepStreamPipeline& pipeline, std::FILE* out, std::string stills_dir)
      : pipeline_(pipeline), out_(out), stills_dir_(std::move(stills_dir)) {}

  struct Item {
    std::size_t index;
    v1::AnalyseEvent event;
  };

  void push(Item item) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      queue_.push_back(std::move(item));
    }
    cv_.notify_all();
  }

  // Writes queued events until `total` videos have ended or the deadline passes.
  bool drain(const std::vector<Video>& videos, Clock::time_point deadline,
             const std::function<void()>& on_video_end) {
    std::size_t ended = 0;
    while (ended < videos.size()) {
      std::unique_lock<std::mutex> lock(mu_);
      if (!cv_.wait_until(lock, deadline, [&] { return !queue_.empty(); })) {
        return false;
      }
      Item item = std::move(queue_.front());
      queue_.pop_front();
      lock.unlock();
      const bool terminal = write(videos[item.index], item);
      if (terminal) {
        ++ended;
        on_video_end();
      }
    }
    return true;
  }

  std::map<std::string, std::uint64_t> counts;

 private:
  bool write(const Video& video, Item& item) {
    v1::AnalyseEvent& e = item.event;
    std::string still_file;
    bool terminal = false;
    if (e.has_still()) {
      counts["stills"] += 1;
      if (!stills_dir_.empty()) {
        char name[64];
        std::snprintf(name, sizeof(name), "/v%05zu_t%010.3f.jpg", item.index, e.still().t_s());
        still_file = stills_dir_ + name;
        std::ofstream(still_file, std::ios::binary) << e.still().jpeg();
      }
      e.mutable_still()->clear_jpeg();
    } else if (e.has_window_end()) {
      counts["windows"] += 1;
      pipeline_.window_delivered(std::to_string(item.index));
      terminal = e.window_end().done();
      counts["done"] += terminal ? 1 : 0;
    } else if (e.has_refusal()) {
      counts["refused"] += 1;
      terminal = true;
    }
    std::string event_json;
    google::protobuf::util::JsonPrintOptions options;
    options.preserve_proto_field_names = true;
    (void)google::protobuf::util::MessageToJsonString(e, &event_json, options);
    std::fprintf(out_, "%s\n", event_line(video.path, item.index, event_json, still_file).c_str());
    std::fflush(out_);
    return terminal;
  }

  DeepStreamPipeline& pipeline_;
  std::FILE* out_;
  std::string stills_dir_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Item> queue_;
};

class QueueSink final : public EventSink {
 public:
  QueueSink(Writer& writer, std::size_t index) : writer_(writer), index_(index) {}
  void on_still(v1::Still still) override {
    v1::AnalyseEvent e;
    *e.mutable_still() = std::move(still);
    writer_.push({index_, std::move(e)});
  }
  void on_window_end(v1::WindowEnd window) override {
    v1::AnalyseEvent e;
    *e.mutable_window_end() = std::move(window);
    writer_.push({index_, std::move(e)});
  }
  void on_refusal(v1::Refusal refusal) override {
    v1::AnalyseEvent e;
    *e.mutable_refusal() = std::move(refusal);
    writer_.push({index_, std::move(e)});
  }

 private:
  Writer& writer_;
  std::size_t index_;
};

int run(Args args) {
  std::unique_ptr<std::ofstream> meta_out;
  std::mutex meta_mu;
  if (!args.record_meta.empty()) {
    meta_out = std::make_unique<std::ofstream>(args.record_meta);
    args.pipeline.record_frame = [&](const FrameRecord& r) {
      std::lock_guard<std::mutex> lock(meta_mu);
      *meta_out << to_json_line(r) << '\n';
    };
  }
  std::unique_ptr<std::ofstream> capture_out;
  std::mutex capture_mu;
  if (!args.capture_tracker.empty()) {
    capture_out = std::make_unique<std::ofstream>(args.capture_tracker);
    args.pipeline.record_capture = [&](const FrameRecord& r, const CaptureExtras& extras) {
      std::string line;
      try {
        line = capture_line(r, extras);
      } catch (const std::exception& e) {
        line = nlohmann::json{{"capture_error", e.what()}, {"ref", r.video_ref}}.dump();
      }
      std::lock_guard<std::mutex> lock(capture_mu);
      *capture_out << line << '\n';
    };
  }
  std::vector<std::string> defects;
  if (!args.render.manifest.empty()) {
    args.render.face_path = args.face_path_word;
    args.render.gpu_id = args.pipeline.gpu_id;
    args.render.batch = args.pipeline.batch != 0 ? args.pipeline.batch : args.pipeline.slots;
    const RenderedConfigs rendered = render_engine_configs(args.render, &defects);
    args.pipeline.objects_config = rendered.objects.config;
    args.pipeline.faces_config = rendered.faces.config;
    args.pipeline.models = {rendered.objects, rendered.faces};
  }
  auto pipeline = defects.empty() ? DeepStreamPipeline::create(args.pipeline, &defects) : nullptr;
  if (!pipeline) {
    for (const auto& d : defects) {
      std::cerr << "refused: " << d << "\n";
    }
    return 1;
  }
  if (args.build_engines) {
    const BuildReport report = pipeline->build_engines();
    for (const auto& b : report.built) {
      std::cerr << "built: " << b << "\n";
    }
    for (const auto& f : report.failed) {
      std::cerr << "failed: " << f << "\n";
    }
    return report.ok ? 0 : 1;
  }

  const std::vector<Video> videos = read_list(args.list);
  std::FILE* out = std::fopen(args.out.c_str(), "w");
  if (out == nullptr) {
    std::cerr << "cannot open " << args.out << "\n";
    return 1;
  }
  std::string error;
  const auto t0 = Clock::now();
  if (!pipeline->start(&error)) {
    std::cerr << "the pipeline did not start: " << error << "\n";
    std::fclose(out);
    return 1;
  }

  Writer writer(*pipeline, out, args.stills_dir);
  std::vector<std::unique_ptr<QueueSink>> sinks;
  std::mutex feed_mu;
  std::condition_variable_any feed_cv;  // _any: its wait takes the feeder's stop token
  std::size_t slots_freed = 0;
  const auto deadline = t0 + std::chrono::seconds(args.deadline_s);

  // Feeds the list into free slots; a video's end frees its slot (after the mux releases it, so
  // a refused submit waits for the next end).
  const auto feed = [&](const std::stop_token& stop) {
    for (std::size_t i = 0; i < videos.size() && !stop.stop_requested(); ++i) {
      SlotJob job;
      v1::AnalyseRequest& r = job.request;
      r.set_video_ref(std::to_string(i));
      r.set_path(videos[i].path);
      r.set_rotation_deg(videos[i].rotation_deg);
      r.set_start_s(videos[i].start_s);
      r.set_sample_every_s(args.sample_every_s);
      r.set_max_stills(args.max_stills);
      r.set_want_faces(args.want_faces);
      r.set_priority(v1::PRIORITY_BACKLOG);
      for (const auto& c : args.classes) {
        r.add_classes(c);
      }
      sinks.push_back(std::make_unique<QueueSink>(writer, i));
      for (;;) {
        const SubmitResult result = pipeline->submit(job, *sinks.back());
        if (result == SubmitResult::kStarted) {
          break;
        }
        if (result != SubmitResult::kNoFreeSlot) {
          std::cerr << "submit refused for " << videos[i].path << "\n";
          return;
        }
        std::unique_lock<std::mutex> lock(feed_mu);
        const std::size_t seen = slots_freed;
        // The slot frees shortly after the video's last event; check again at least each second.
        // A stop request (the drain threw) ends the wait at once.
        feed_cv.wait_for(lock, stop, std::chrono::seconds(1), [&] { return slots_freed != seen; });
        if (stop.stop_requested() || Clock::now() > deadline) {
          return;
        }
      }
    }
  };
  const bool finished = feed_and_drain(feed, [&] {
    return writer.drain(videos, deadline, [&] {
      {
        std::lock_guard<std::mutex> lock(feed_mu);
        ++slots_freed;
      }
      feed_cv.notify_all();
    });
  });
  const double wall_s = std::chrono::duration<double>(Clock::now() - t0).count();
  const PipelineStats st = pipeline->stats();
  pipeline->stop();

  std::fprintf(out,
               "{\"type\":\"run\",\"videos\":%zu,\"done\":%llu,\"refused\":%llu,\"windows\":%llu,"
               "\"stills\":%llu,\"frames_decoded\":%llu,\"frames_inferred\":%llu,"
               "\"decode_errors\":%llu,\"host_frame_bytes\":%llu,\"media_s\":%.3f,"
               "\"wall_s\":%.3f,\"slots\":%u,\"finished\":%s}\n",
               videos.size(), static_cast<unsigned long long>(writer.counts["done"]),
               static_cast<unsigned long long>(writer.counts["refused"]),
               static_cast<unsigned long long>(st.windows),
               static_cast<unsigned long long>(st.stills),
               static_cast<unsigned long long>(st.frames_decoded),
               static_cast<unsigned long long>(st.frames_inferred),
               static_cast<unsigned long long>(st.decode_errors),
               static_cast<unsigned long long>(st.host_frame_bytes), st.media_seconds, wall_s,
               st.slots_total, finished ? "true" : "false");
  std::fclose(out);
  return finished ? 0 : 1;
}

}  // namespace
}  // namespace op::video_engine

int main(int argc, char** argv) {
  op::video_engine::Args args;
  try {
    op::video_engine::parse(argc, argv, &args);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    op::video_engine::usage();
    return 2;
  }
  try {
    return op::video_engine::run(std::move(args));
  } catch (const std::exception& e) {
    std::cerr << "video_engine_batch: " << e.what() << "\n";
    return 1;
  }
}
