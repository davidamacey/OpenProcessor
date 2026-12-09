#include "pipeline/pipeline.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <pipeline.hpp>
#include <stdexcept>
#include <utility>

#include "core/refusal.hpp"
#include "gstnvdsmeta.h"
#include "pipeline/capture_probe.hpp"
#include "pipeline/loop_shutdown.hpp"
#include "pipeline/meta_reader.hpp"

namespace op::video_engine {

namespace {

// A slot holding more undelivered windows than this stops decoding until its client catches up.
constexpr std::uint32_t kMaxUndeliveredWindows = 2;
// Frames of detections the capture holds at the tracker's input before a frame is read at the end
// of the chain: 16 slots, a batch each, and the queues between.
constexpr std::size_t kCaptureInputFrames = 4096;
// A released slot whose GST_NVEVENT_PAD_DELETED never reaches the sink is freed after this.
constexpr unsigned kForceFreeAfterS = 30;

// The elements of the fixed chain and the slot bins: the GStreamer registry must hold them all.
constexpr const char* kElements[] = {"nvurisrcbin", "nvvideoconvert", "capsfilter", "nvstreammux",
                                     "queue",       "nvinfer",        "nvtracker",  "fakesink"};

bool request_has_video(const v1::AnalyseRequest& r) {
  return r.duration_s() > 0.0 && r.frame_rate() > 0.0;
}

// Service Maker's loop thread, as end_loop_thread() drives it.
class ServiceMakerLoop final : public LoopHandle {
 public:
  ServiceMakerLoop(deepstream::Pipeline& pipeline, GstElement* bin)
      : pipeline_(pipeline), bin_(bin) {}

  void request_stop() override { pipeline_.stop(); }

  // The bus watch Service Maker installs quits the loop on EOS; posting one ends the loop without
  // waiting for the EOS of request_stop to travel the chain (gst_bus_post takes the message).
  void end_loop() override {
    GstBus* bus = gst_element_get_bus(bin_);
    gst_bus_post(bus, gst_message_new_eos(GST_OBJECT(bin_)));
    gst_object_unref(bus);
  }

  void join() override { pipeline_.wait(); }

 private:
  deepstream::Pipeline& pipeline_;
  GstElement* bin_;
};

}  // namespace

// Forwards a slot's events to the client's sink, counts them, and brakes the slot when its
// client falls behind. Called with mu_ held.
class DeepStreamPipeline::SlotSink final : public EventSink {
 public:
  SlotSink(DeepStreamPipeline& owner, Slot& slot, EventSink& target)
      : owner_(owner), slot_(slot), target_(&target) {}

  void detach() { target_ = nullptr; }

  void on_still(v1::Still still) override;
  void on_window_end(v1::WindowEnd window) override;
  void on_refusal(v1::Refusal refusal) override;

 private:
  DeepStreamPipeline& owner_;
  Slot& slot_;
  EventSink* target_;
};

struct DeepStreamPipeline::Slot {
  enum class State : std::uint8_t { kFree, kStarting, kRunning, kDraining };

  std::uint32_t index = 0;
  State state = State::kFree;
  std::uint64_t generation = 0;
  SlotJob job;
  std::unique_ptr<SlotSink> sink;
  std::unique_ptr<WindowBuilder> builder;
  std::unique_ptr<SlotBin> bin;
  StreamClock clock;  // the slot's segment, for the batch reader; not reset with the slot
  std::vector<std::uint64_t> pending_terminated;
  std::uint32_t pending_decode_errors = 0;
  std::uint32_t undelivered = 0;
  bool braked = false;

  void reset() {
    state = State::kFree;
    job = SlotJob{};
    builder.reset();
    sink.reset();
    bin.reset();
    pending_terminated.clear();
    pending_decode_errors = 0;
    undelivered = 0;
    braked = false;
  }
};

void DeepStreamPipeline::SlotSink::on_still(v1::Still still) {
  owner_.stats_.stills += 1;
  if (target_ != nullptr) {
    target_->on_still(std::move(still));
  }
}

void DeepStreamPipeline::SlotSink::on_window_end(v1::WindowEnd window) {
  PipelineStats& st = owner_.stats_;
  const v1::WindowCounters& c = window.counters();
  st.frames_decoded += c.frames_decoded();
  st.frames_inferred += c.frames_inferred();
  st.decode_errors += c.decode_errors();
  st.host_frame_bytes += c.host_frame_bytes();
  st.media_seconds += std::max(0.0, window.end_s() - window.start_s());
  st.windows += 1;
  if (target_ == nullptr) {
    return;
  }
  slot_.undelivered += 1;
  if (!window.done() && slot_.undelivered > kMaxUndeliveredWindows && slot_.bin && !slot_.braked) {
    slot_.bin->brake(true);
    slot_.braked = true;
  }
  target_->on_window_end(std::move(window));
}

void DeepStreamPipeline::SlotSink::on_refusal(v1::Refusal refusal) {
  owner_.stats_.refusals[refusal.code()] += 1;
  if (target_ != nullptr) {
    target_->on_refusal(std::move(refusal));
  }
}

// -- construction ---------------------------------------------------------------------------------

DeepStreamPipeline::DeepStreamPipeline(PipelineOptions options) : options_(std::move(options)) {}

DeepStreamPipeline::~DeepStreamPipeline() { stop(); }

std::unique_ptr<DeepStreamPipeline> DeepStreamPipeline::create(PipelineOptions options,
                                                               std::vector<std::string>* defects) {
  // The new nvstreammux is chosen by this variable when the element is made (nvstreammux New
  // page); it batches each source at its own size.
  setenv("USE_NEW_NVSTREAMMUX", "yes", 1);
  gst_init(nullptr, nullptr);

  if (options.slots == 0) {
    defects->emplace_back("slots: at least one slot is needed");
  }
  if (options.batch == 0) {
    options.batch = options.slots;
  }
  std::unique_ptr<DeepStreamPipeline> p(new DeepStreamPipeline(std::move(options)));
  const PipelineOptions& o = p->options_;

  p->objects_ = read_nvinfer_config(o.objects_config, defects);
  p->detectors_.objects_id = p->objects_.gie_id;
  if (p->objects_.labels_file.empty()) {
    defects->push_back(std::filesystem::path(o.objects_config).filename().string() +
                       ": names no labelfile-path; classes are named from it");
  } else {
    p->detectors_.object_labels = read_labels(p->objects_.labels_file, defects);
  }
  if (o.face_path != FacePath::kNone) {
    p->faces_ = read_nvinfer_config(o.faces_config, defects);
    p->detectors_.faces_id = p->faces_.gie_id;
    if (p->faces_.gie_id == p->objects_.gie_id) {
      defects->push_back(std::filesystem::path(o.faces_config).filename().string() +
                         ": gie-unique-id equals the object detector's");
    }
    if (o.face_path == FacePath::kSecondary) {
      // Face path P runs on the person boxes: the class id must be the labels file's "person".
      const auto& labels = p->detectors_.object_labels;
      const auto person = std::find(labels.begin(), labels.end(), "person");
      const int person_id = person == labels.end() ? -1 : static_cast<int>(person - labels.begin());
      if (p->faces_.process_mode != 2 || p->faces_.operate_on_gie_id != p->objects_.gie_id ||
          p->faces_.operate_on_class_ids != std::vector<int>{person_id}) {
        defects->push_back(std::filesystem::path(o.faces_config).filename().string() +
                           ": face path P needs process-mode=2 on the object detector's "
                           "gie-unique-id and operate-on-class-ids = the labels file's person id");
      }
    } else if (p->faces_.process_mode != 1) {
      defects->push_back(std::filesystem::path(o.faces_config).filename().string() +
                         ": face path F needs process-mode=1");
    }
  } else {
    p->detectors_.faces_id = -1;
  }
  p->shadow_age_ = read_tracker_shadow_age(o.tracker_config, kTrackExpiryFrames, defects);
  if (o.record_capture) {
    check_tracker_capture_outputs(o.tracker_config, defects);
    p->capture_inputs_ = std::make_unique<InputStore>(kCaptureInputFrames);
  }
  if (!defects->empty()) {
    return nullptr;
  }
  for (std::uint32_t i = 0; i < o.slots; ++i) {
    auto s = std::make_unique<Slot>();
    s->index = i;
    p->slots_.emplace_back(std::move(s));
  }
  p->stats_.slots_total = o.slots;
  return p;
}

ModelFacts DeepStreamPipeline::label_of(const NvinferConfig& c) const {
  ModelFacts f;
  f.engine_built = !c.engine_file.empty() && std::filesystem::exists(c.engine_file);
  for (const RenderedModel& m : options_.models) {
    if (m.config == c.path) {
      f.name = m.name;
      f.precision = m.precision;
      return f;
    }
  }
  const std::string& file = c.onnx_file.empty() ? c.engine_file : c.onnx_file;
  f.name = std::filesystem::path(file).stem().string();
  f.precision = precision_of(c.network_mode);
  return f;
}

std::vector<NvinferConfig> DeepStreamPipeline::nvinfer_configs() const {
  std::vector<NvinferConfig> out{objects_};
  if (options_.face_path != FacePath::kNone) {
    out.push_back(faces_);
  }
  return out;
}

bool DeepStreamPipeline::start(std::string* error) {
  const PipelineOptions& o = options_;
  const auto batch = static_cast<int>(o.batch);
  try {
    pipeline_ = std::make_unique<deepstream::Pipeline>("op-video-engine");
    deepstream::Pipeline& p = *pipeline_;
    p.add("nvstreammux", "mux", "batch-size", batch, "drop-pipeline-eos", true);
    if (!o.mux_config.empty()) {
      p["mux"].set("config-file-path", o.mux_config);
    }
    std::vector<std::string> chain{"mux", "q_objects", "objects"};
    p.add("queue", "q_objects")
        .add("nvinfer", "objects", "config-file-path", o.objects_config, "batch-size", batch,
             "gpu-id", o.gpu_id);
    if (o.face_path == FacePath::kPrimary) {
      p.add("nvinfer", "faces", "config-file-path", o.faces_config, "batch-size", batch, "gpu-id",
            o.gpu_id);
      chain.emplace_back("faces");
    }
    p.add("queue", "q_tracker")
        .add("nvtracker", "tracker", "ll-lib-file", o.tracker_lib, "ll-config-file",
             o.tracker_config, "gpu-id", o.gpu_id);
    chain.insert(chain.end(), {"q_tracker", "tracker"});
    if (capture_inputs_) {
      attach_tracker_input_probe(GST_ELEMENT(p["tracker"].getGObject()), capture_inputs_.get());
    }
    if (o.face_path == FacePath::kSecondary) {
      p.add("queue", "q_faces")
          .add("nvinfer", "faces", "config-file-path", o.faces_config, "batch-size", batch,
               "gpu-id", o.gpu_id);
      chain.insert(chain.end(), {"q_faces", "faces"});
    }
    p.add("queue", "q_sink").add("fakesink", "sink", "sync", false, "async", false, "qos", false);
    chain.insert(chain.end(), {"q_sink", "sink"});
    for (std::size_t i = 0; i + 1 < chain.size(); ++i) {
      p.link(chain[i], chain[i + 1]);
    }

    bin_ = GST_ELEMENT(p.getGObject());
    mux_ = GST_ELEMENT(p["mux"].getGObject());
    attach_sink_probe(GST_ELEMENT(p["sink"].getGObject()), this);
    GstBus* bus = gst_element_get_bus(bin_);
    gst_bus_set_sync_handler(bus, &DeepStreamPipeline::bus_sync, this, nullptr);
    gst_object_unref(bus);
    encoder_ = std::make_unique<StillEncoder>(o.gpu_id, o.jpeg_quality);
    p.start();
  } catch (const std::exception& e) {
    *error = e.what();
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  running_ = true;
  return true;
}

void DeepStreamPipeline::stop() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!running_) {
      return;
    }
    running_ = false;
    for (auto& s : slots_) {
      if (s->sink) {
        s->sink->detach();
      }
    }
  }
  ServiceMakerLoop loop(*pipeline_, bin_);
  end_loop_thread(loop);
}

// -- the server's calls ---------------------------------------------------------------------------

DeepStreamPipeline::Slot* DeepStreamPipeline::slot_of_ref(const std::string& video_ref) {
  for (auto& s : slots_) {
    if ((s->state == Slot::State::kStarting || s->state == Slot::State::kRunning) &&
        s->job.request.video_ref() == video_ref) {
      return s.get();
    }
  }
  return nullptr;
}

DeepStreamPipeline::Slot* DeepStreamPipeline::live_slot(std::uint32_t slot,
                                                        std::uint64_t generation) {
  if (slot >= slots_.size()) {
    return nullptr;
  }
  Slot* s = slots_[slot].get();
  return s->generation == generation ? s : nullptr;
}

SubmitResult DeepStreamPipeline::submit(SlotJob job, EventSink& sink) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!running_) {
    return SubmitResult::kNotReady;
  }
  if (slot_of_ref(job.request.video_ref()) != nullptr) {
    return SubmitResult::kDuplicate;
  }
  const auto free = std::find_if(slots_.begin(), slots_.end(),
                                 [](const auto& s) { return s->state == Slot::State::kFree; });
  if (free == slots_.end()) {
    return SubmitResult::kNoFreeSlot;
  }
  Slot& s = **free;
  s.reset();
  s.state = Slot::State::kStarting;
  s.generation = next_generation_++;
  s.job = std::move(job);
  s.sink = std::make_unique<SlotSink>(*this, s, sink);
  s.builder = std::make_unique<WindowBuilder>(s.job.request, detectors_, *s.sink, shadow_age_);
  stats_.slots_busy += 1;
  schedule(LoopTask::kStart, s.index, s.generation);
  return SubmitResult::kStarted;
}

bool DeepStreamPipeline::cancel(const std::string& video_ref) {
  std::lock_guard<std::mutex> lock(mu_);
  Slot* s = slot_of_ref(video_ref);
  if (s == nullptr) {
    return false;
  }
  s->sink->detach();
  end_slot(*s);
  return true;
}

void DeepStreamPipeline::window_delivered(const std::string& video_ref) {
  std::lock_guard<std::mutex> lock(mu_);
  Slot* s = slot_of_ref(video_ref);
  if (s == nullptr || s->undelivered == 0) {
    return;
  }
  s->undelivered -= 1;
  if (s->braked && s->undelivered <= kMaxUndeliveredWindows && s->bin) {
    s->bin->brake(false);
    s->braked = false;
  }
}

PipelineStats DeepStreamPipeline::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  return stats_;
}

// -- slot ends ------------------------------------------------------------------------------------

void DeepStreamPipeline::end_slot(Slot& s) {
  if (s.state == Slot::State::kFree || s.state == Slot::State::kDraining) {
    return;
  }
  const bool started = s.state == Slot::State::kRunning;
  s.state = Slot::State::kDraining;
  if (started) {
    schedule(LoopTask::kRemove, s.index, s.generation);
  }
  // A slot still starting has no bin yet: kStart finds it draining and frees it.
}

void DeepStreamPipeline::refuse_slot(Slot& s, v1::Refusal refusal) {
  if (s.state != Slot::State::kRunning) {
    return;
  }
  s.builder->refuse(std::move(refusal));
  end_slot(s);
}

void DeepStreamPipeline::on_decoder_refused(std::uint32_t slot, std::uint64_t generation,
                                            const std::string& decoders) {
  std::lock_guard<std::mutex> lock(mu_);
  if (Slot* s = live_slot(slot, generation)) {
    if (auto refusal = refusal_for_decoder(decoders)) {
      refuse_slot(*s, *refusal);
    }
  }
}

void DeepStreamPipeline::on_seek_due(std::uint32_t slot, std::uint64_t generation) {
  schedule(LoopTask::kSeek, slot, generation);
}

void DeepStreamPipeline::on_stream_eos(std::uint32_t slot) {
  std::lock_guard<std::mutex> lock(mu_);
  if (slot >= slots_.size()) {
    return;
  }
  Slot& s = *slots_[slot];
  if (s.state != Slot::State::kRunning) {
    return;
  }
  if (!s.builder->finish()) {
    s.builder->refuse(refusal_for_no_video(request_has_video(s.job.request)));
  }
  end_slot(s);
}

void DeepStreamPipeline::on_pad_deleted(std::uint32_t slot) {
  std::lock_guard<std::mutex> lock(mu_);
  if (slot >= slots_.size() || slots_[slot]->state != Slot::State::kDraining) {
    return;
  }
  slots_[slot]->reset();
  stats_.slots_busy -= 1;
}

// -- the bus --------------------------------------------------------------------------------------

GstBusSyncReply DeepStreamPipeline::bus_sync(GstBus* /*bus*/, GstMessage* message, gpointer self) {
  return static_cast<DeepStreamPipeline*>(self)->on_bus(message);
}

GstBusSyncReply DeepStreamPipeline::on_bus(GstMessage* message) {
  const GstMessageType type = GST_MESSAGE_TYPE(message);
  if (type != GST_MESSAGE_ERROR && type != GST_MESSAGE_WARNING) {
    return GST_BUS_PASS;
  }
  std::uint32_t slot = 0;
  std::uint64_t generation = 0;
  if (!slot_of_object(GST_MESSAGE_SRC(message), &slot, &generation)) {
    return GST_BUS_PASS;  // the fixed chain's own messages: Service Maker reports them
  }
  GError* err = nullptr;
  gchar* debug = nullptr;
  if (type == GST_MESSAGE_ERROR) {
    gst_message_parse_error(message, &err, &debug);
  } else {
    gst_message_parse_warning(message, &err, &debug);
  }
  const SourceFault fault = source_fault_of(err, debug != nullptr ? debug : "");
  const std::string detail = std::string(GST_OBJECT_NAME(GST_MESSAGE_SRC(message))) + ": " +
                             (err != nullptr ? err->message : "");
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (Slot* s = live_slot(slot, generation)) {
      if (type == GST_MESSAGE_ERROR) {
        refuse_slot(*s, refusal_for_fault(fault, request_has_video(s->job.request), detail));
      } else if (fault == SourceFault::kDecode) {
        s->pending_decode_errors += 1;
      }
    }
  }
  if (err != nullptr) {
    g_error_free(err);
  }
  g_free(debug);
  // A slot's error is the slot's refusal, not the pipeline's failure.
  return type == GST_MESSAGE_ERROR ? GST_BUS_DROP : GST_BUS_PASS;
}

// -- batches --------------------------------------------------------------------------------------

void DeepStreamPipeline::on_batch(GstBuffer* buffer) {
  NvDsBatchMeta* meta = gst_buffer_get_nvds_batch_meta(buffer);
  if (meta == nullptr) {
    return;
  }
  GstMapInfo map{};
  NvBufSurface* surface = nullptr;
  if (gst_buffer_map(buffer, &map, GST_MAP_READ) != FALSE) {
    surface = reinterpret_cast<NvBufSurface*>(map.data);
  }
  // slots_ is built once and never resized, and each clock locks itself: no mu_ needed here.
  BatchRead read = read_batch(meta, surface, [this](std::uint32_t slot, std::uint64_t pts_ns) {
    return slot < slots_.size() ? slots_[slot]->clock.presentation_time_s(pts_ns)
                                : static_cast<double>(pts_ns) / 1e9;
  });

  TrackerLists tracker_lists;
  if (options_.record_capture) {
    tracker_lists = read_tracker_lists(meta);
  }

  struct Wanted {
    std::size_t frame;
    std::uint64_t generation;
    bool still;
  };
  std::vector<Wanted> wanted;
  std::vector<NvDsFrameMeta*> to_encode;
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& [slot, ids] : read.terminated_without_frame) {
      if (slot < slots_.size() && slots_[slot]->state == Slot::State::kRunning) {
        auto& pending = slots_[slot]->pending_terminated;
        pending.insert(pending.end(), ids.begin(), ids.end());
      }
    }
    for (std::size_t i = 0; i < read.frames.size(); ++i) {
      SlotFrame& sf = read.frames[i];
      if (sf.slot >= slots_.size()) {
        continue;
      }
      Slot& s = *slots_[sf.slot];
      if (s.state != Slot::State::kRunning) {
        continue;  // a cancelled or refused slot's frames still in flight
      }
      sf.frame.terminated.insert(sf.frame.terminated.end(), s.pending_terminated.begin(),
                                 s.pending_terminated.end());
      s.pending_terminated.clear();
      sf.frame.decode_errors += s.pending_decode_errors;
      s.pending_decode_errors = 0;
      const bool still = s.builder->wants_still(sf.frame);
      wanted.push_back(Wanted{i, s.generation, still});
      if (still) {
        to_encode.push_back(sf.meta);
      }
    }
  }

  std::vector<EncodedStill> stills;
  if (!to_encode.empty()) {
    stills = encoder_->encode(surface, to_encode);
  }

  {
    std::lock_guard<std::mutex> lock(mu_);
    std::size_t next_still = 0;
    for (const Wanted& w : wanted) {
      EncodedStill still;
      if (w.still) {
        still = std::move(stills[next_still++]);
      }
      const SlotFrame& sf = read.frames[w.frame];
      Slot* s = live_slot(sf.slot, w.generation);
      if (s == nullptr || s->state != Slot::State::kRunning) {
        continue;
      }
      if (s->builder->frames_seen() == 0 && s->bin) {
        s->builder->set_decoder(s->bin->decoders());
      }
      if (options_.record_frame) {
        options_.record_frame(FrameRecord{s->job.request.video_ref(), sf.frame, still.outcome});
      }
      if (options_.record_capture) {
        options_.record_capture(FrameRecord{s->job.request.video_ref(), sf.frame, still.outcome},
                                capture_extras_for(sf, tracker_lists, *capture_inputs_));
      }
      s->builder->add_frame(sf.frame, still.outcome, std::move(still.jpeg));
    }
  }
  if (surface != nullptr) {
    gst_buffer_unmap(buffer, &map);
  }
}

// -- main-loop tasks ------------------------------------------------------------------------------

namespace {

struct TaskArgs {
  DeepStreamPipeline* owner;
  int task;
  std::uint32_t slot;
  std::uint64_t generation;
  void (*run)(DeepStreamPipeline*, int, std::uint32_t, std::uint64_t);
};

gboolean run_task(gpointer data) {
  const auto* a = static_cast<const TaskArgs*>(data);
  a->run(a->owner, a->task, a->slot, a->generation);
  return G_SOURCE_REMOVE;
}

void free_task(gpointer data) { delete static_cast<TaskArgs*>(data); }

}  // namespace

void DeepStreamPipeline::schedule(LoopTask task, std::uint32_t slot, std::uint64_t generation,
                                  unsigned delay_s) {
  auto* args = new TaskArgs{this, static_cast<int>(task), slot, generation,
                            [](DeepStreamPipeline* p, int t, std::uint32_t s, std::uint64_t g) {
                              p->run(static_cast<LoopTask>(t), s, g);
                            }};
  if (delay_s == 0) {
    g_idle_add_full(G_PRIORITY_DEFAULT, &run_task, args, &free_task);
  } else {
    g_timeout_add_seconds_full(G_PRIORITY_DEFAULT, delay_s, &run_task, args, &free_task);
  }
}

void DeepStreamPipeline::run(LoopTask task, std::uint32_t slot, std::uint64_t generation) {
  std::unique_lock<std::mutex> lock(mu_);
  Slot* s = live_slot(slot, generation);
  if (s == nullptr) {
    return;
  }
  switch (task) {
    case LoopTask::kStart: {
      if (s->state == Slot::State::kDraining) {  // cancelled before it started
        s->reset();
        stats_.slots_busy -= 1;
        return;
      }
      // Building the bin posts bus messages from this thread (a decoder warning, a source error)
      // and the bus handler takes mu_: holding it here is a self-deadlock that wedged the engine
      // (a thread dump showed this loop inside sync_state_with_parent, under run, inside on_bus's
      // lock). The slot is running before the bin exists, so a message posted during the build
      // finds a slot that can be refused, as one from another thread did while this call held mu_.
      const v1::AnalyseRequest request = s->job.request;
      s->state = Slot::State::kRunning;
      lock.unlock();
      std::unique_ptr<SlotBin> bin =
          SlotBin::start(bin_, mux_, slot, generation, request.path(), request.rotation_deg(),
                         request.start_s(), options_.gpu_id, &s->clock, this);
      lock.lock();
      // Only this loop and the pad-deleted event reset a slot, and the pad exists only from here.
      if (!bin) {
        if (s->state == Slot::State::kRunning) {
          v1::Refusal refusal;
          refusal.set_code(v1::VIDEO_UNREADABLE);
          refusal.set_detail("the source could not be built for this file");
          s->builder->refuse(refusal);
        }
        s->reset();
        stats_.slots_busy -= 1;
        return;
      }
      // A cancel or a refusal during the build left the slot draining and queued its kRemove,
      // which runs after this task and finds the bin.
      s->bin = std::move(bin);
      return;
    }
    case LoopTask::kSeek:
      if (s->state == Slot::State::kRunning && s->bin) {
        // Not under mu_ (see kRemove). The bin outlives this call: only kRemove, run later on this
        // same loop, and the pad-deleted event that follows it, take it out of the slot.
        SlotBin* bin = s->bin.get();
        lock.unlock();
        bin->seek();
      }
      return;
    case LoopTask::kRemove:
      if (s->state == Slot::State::kDraining && s->bin) {
        // Stopping a bin waits for its streaming thread, and that thread can be waiting for mu_
        // (the gate's on_decoder_refused, the bus handler, or the batch it pushed into the mux and
        // the sink probe's on_batch behind it). Holding mu_ here wedged the whole engine at the
        // first cancel of a video with batches in flight: every later call blocked on mu_.
        const std::unique_ptr<SlotBin> bin = std::move(s->bin);
        lock.unlock();
        bin->remove();
        schedule(LoopTask::kForceFree, slot, generation, kForceFreeAfterS);
      }
      return;
    case LoopTask::kForceFree:
      if (s->state == Slot::State::kDraining) {
        std::cerr << "video engine: slot " << slot << " freed without its pad-deleted event\n";
        s->reset();
        stats_.slots_busy -= 1;
      }
      return;
  }
}

// -- engines and facts ----------------------------------------------------------------------------

BuildReport DeepStreamPipeline::build_engines() {
  BuildReport report;
  report.ok = true;
  for (const NvinferConfig& c : nvinfer_configs()) {
    const std::string name = label_of(c).name;
    if (!c.engine_file.empty() && std::filesystem::exists(c.engine_file)) {
      continue;
    }
    // nvinfer builds a missing engine when it starts (READY to PAUSED) and serialises it next
    // to the ONNX as <onnx>_b<batch>_gpu<id>_<precision>.engine (nvdsinfer_model_builder.cpp).
    GstElement* infer = gst_element_factory_make("nvinfer", nullptr);
    if (infer == nullptr) {
      report.ok = false;
      report.failed.push_back(name + ": the nvinfer element is not in the registry");
      continue;
    }
    g_object_set(infer, "config-file-path", c.path.c_str(), "batch-size",
                 static_cast<guint>(options_.batch), "gpu-id", static_cast<guint>(options_.gpu_id),
                 nullptr);
    const GstStateChangeReturn started = gst_element_set_state(infer, GST_STATE_PAUSED);
    gst_element_set_state(infer, GST_STATE_NULL);
    gst_object_unref(infer);
    if (started != GST_STATE_CHANGE_FAILURE && std::filesystem::exists(c.engine_file)) {
      report.built.push_back(name);
    } else {
      report.ok = false;
      report.failed.push_back(name + ": no engine at " + c.engine_file + " after the build");
    }
  }
  return report;
}

EngineFacts DeepStreamPipeline::facts() const {
  EngineFacts f;
  for (const NvinferConfig& c : nvinfer_configs()) {
    f.models.push_back(label_of(c));
  }
  f.registry_ok = std::all_of(std::begin(kElements), std::end(kElements), [](const char* e) {
    GstElementFactory* factory = gst_element_factory_find(e);
    if (factory == nullptr) {
      return false;
    }
    gst_object_unref(factory);
    return true;
  });
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, options_.gpu_id) == cudaSuccess) {
    f.gpu_name = prop.name;
    char uuid[64];
    const auto* b = reinterpret_cast<const unsigned char*>(prop.uuid.bytes);
    std::snprintf(uuid, sizeof(uuid),
                  "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0],
                  b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
                  b[14], b[15]);
    f.gpu_uuid = uuid;
  }
  return f;
}

}  // namespace op::video_engine
