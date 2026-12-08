#include "pipeline/slots.hpp"

#include <cstdlib>
#include <cstring>

namespace op::video_engine {

namespace {

constexpr const char* kSlotCaps = "video/x-raw(memory:NVMM), format=NV12";

// The width and height of a caps' first structure; zero when either is missing.
FrameSize size_of_caps(const GstCaps* caps) {
  const GstStructure* st = caps != nullptr ? gst_caps_get_structure(caps, 0) : nullptr;
  gint width = 0;
  gint height = 0;
  if (st == nullptr || gst_structure_get_int(st, "width", &width) == FALSE ||
      gst_structure_get_int(st, "height", &height) == FALSE || width <= 0 || height <= 0) {
    return FrameSize{};
  }
  return FrameSize{static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)};
}

}  // namespace

SourceFault source_fault_of(const GError* error, const std::string& debug) {
  if (error == nullptr) {
    return SourceFault::kOther;
  }
  if ((error->domain == GST_CORE_ERROR && error->code == GST_CORE_ERROR_MISSING_PLUGIN) ||
      (error->domain == GST_STREAM_ERROR && error->code == GST_STREAM_ERROR_CODEC_NOT_FOUND)) {
    return SourceFault::kMissingPlugin;
  }
  if (error->domain == GST_STREAM_ERROR) {
    switch (error->code) {
      case GST_STREAM_ERROR_DEMUX:
        // qtdemux's "This file contains no playable streams." carries this debug text, both
        // for a file without a moov and for one whose only video track it dropped as a
        // "preview" (gst_qtdemux_post_no_playable_stream_error).
        return debug.find("no known streams found") != std::string::npos
                   ? SourceFault::kNoPlayableStream
                   : SourceFault::kDemux;
      case GST_STREAM_ERROR_WRONG_TYPE:
      case GST_STREAM_ERROR_TYPE_NOT_FOUND:
        return SourceFault::kNotAVideo;
      case GST_STREAM_ERROR_DECODE:
        return SourceFault::kDecode;
      default:
        break;
    }
  }
  return SourceFault::kOther;
}

bool slot_of_object(GstObject* object, std::uint32_t* slot, std::uint64_t* generation) {
  for (GstObject* o = object; o != nullptr; o = GST_OBJECT_PARENT(o)) {
    const gchar* name = GST_OBJECT_NAME(o);
    if (name == nullptr || std::strncmp(name, "slot", 4) != 0) {
      continue;
    }
    char* end = nullptr;
    const unsigned long n = std::strtoul(name + 4, &end, 10);
    if (end == name + 4 || *end != '-') {
      continue;
    }
    const char* gen_start = end + 1;
    const unsigned long long g = std::strtoull(gen_start, &end, 10);
    if (end == gen_start || *end != '\0') {
      continue;
    }
    *slot = static_cast<std::uint32_t>(n);
    *generation = static_cast<std::uint64_t>(g);
    return true;
  }
  return false;
}

std::unique_ptr<SlotBin> SlotBin::start(GstElement* pipeline, GstElement* mux, std::uint32_t slot,
                                        std::uint64_t generation, const std::string& path,
                                        int rotation_deg, double start_s, int gpu_id,
                                        StreamClock* clock, SlotListener* listener) {
  std::unique_ptr<SlotBin> s(new SlotBin());
  s->pipeline_ = pipeline;
  s->mux_ = mux;
  s->slot_ = slot;
  s->generation_ = generation;
  s->start_s_ = start_s;
  s->rotation_deg_ = rotation_deg;
  s->clock_ = clock;
  clock->reset();
  s->listener_ = listener;
  s->gate_ = start_s > 0.0 ? Gate::kSeekPending : Gate::kFirstBuffer;

  const std::string name = "slot" + std::to_string(slot) + "-" + std::to_string(generation);
  GstElement* bin = gst_bin_new(name.c_str());
  GstElement* uri = gst_element_factory_make("nvurisrcbin", nullptr);
  GstElement* conv = gst_element_factory_make("nvvideoconvert", nullptr);
  GstElement* caps = gst_element_factory_make("capsfilter", nullptr);
  if (bin == nullptr || uri == nullptr || conv == nullptr || caps == nullptr) {
    for (GstElement* e : {bin, uri, conv, caps}) {
      if (e != nullptr) {
        gst_object_unref(e);
      }
    }
    return nullptr;
  }
  gchar* uri_text = gst_filename_to_uri(path.c_str(), nullptr);
  g_object_set(uri, "uri", uri_text, "gpu-id", gpu_id, "disable-audio", TRUE, "source-id",
               static_cast<gint>(slot), nullptr);
  g_free(uri_text);
  g_object_set(conv, "flip-method", flip_method_for_rotation(rotation_deg), "gpu-id", gpu_id,
               nullptr);
  GstCaps* nv12 = gst_caps_from_string(kSlotCaps);
  g_object_set(caps, "caps", nv12, nullptr);
  gst_caps_unref(nv12);
  gst_bin_add_many(GST_BIN(bin), uri, conv, caps, nullptr);
  if (gst_element_link(conv, caps) == FALSE) {
    gst_object_unref(bin);
    return nullptr;
  }
  s->bin_ = bin;
  s->uri_ = uri;
  s->conv_ = conv;
  s->caps_ = caps;
  g_signal_connect(uri, "pad-added", G_CALLBACK(&SlotBin::on_pad_added), s.get());
  g_signal_connect(bin, "deep-element-added", G_CALLBACK(&SlotBin::on_deep_element_added), s.get());

  GstPad* caps_src = gst_element_get_static_pad(caps, "src");
  GstPad* ghost = gst_ghost_pad_new("src", caps_src);
  gst_object_unref(caps_src);
  gst_element_add_pad(bin, ghost);

  GstPad* conv_sink = gst_element_get_static_pad(conv, "sink");
  gst_pad_add_probe(
      conv_sink,
      static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_EVENT_BOTH |
                                   GST_PAD_PROBE_TYPE_EVENT_FLUSH),
      &SlotBin::gate_probe, s.get(), nullptr);
  gst_object_unref(conv_sink);

  gst_bin_add(GST_BIN(pipeline), bin);
  const std::string pad_name = "sink_" + std::to_string(slot);
  s->mux_pad_ = gst_element_request_pad_simple(mux, pad_name.c_str());
  if (s->mux_pad_ == nullptr || gst_pad_link(ghost, s->mux_pad_) != GST_PAD_LINK_OK) {
    s->remove();
    return nullptr;
  }
  gst_element_sync_state_with_parent(bin);
  return s;
}

SlotBin::~SlotBin() { remove(); }

void SlotBin::remove() {
  if (removed_ || bin_ == nullptr) {
    return;
  }
  removed_ = true;
  brake(false);
  gst_element_set_state(bin_, GST_STATE_NULL);
  if (mux_pad_ != nullptr) {
    // As NVIDIA's runtime add/delete app: clear the pad's flushing state, then release it.
    gst_pad_send_event(mux_pad_, gst_event_new_flush_stop(FALSE));
    gst_element_release_request_pad(mux_, mux_pad_);
    gst_object_unref(mux_pad_);
    mux_pad_ = nullptr;
  }
  gst_bin_remove(GST_BIN(pipeline_), bin_);
  bin_ = nullptr;
  uri_ = nullptr;
  conv_ = nullptr;
  caps_ = nullptr;
}

void SlotBin::brake(bool on) {
  std::lock_guard<std::mutex> lock(mu_);
  if (conv_ == nullptr || on == (brake_id_ != 0)) {
    return;
  }
  GstPad* src = gst_element_get_static_pad(conv_, "src");
  if (on) {
    brake_id_ =
        gst_pad_add_probe(src, GST_PAD_PROBE_TYPE_BLOCK_DOWNSTREAM, nullptr, nullptr, nullptr);
  } else {
    gst_pad_remove_probe(src, brake_id_);
    brake_id_ = 0;
  }
  gst_object_unref(src);
}

void SlotBin::seek() {
  if (uri_ == nullptr || gate_.load() != Gate::kSeekScheduled) {
    return;
  }
  const auto flags = static_cast<GstSeekFlags>(GST_SEEK_FLAG_FLUSH | GST_SEEK_FLAG_KEY_UNIT |
                                               GST_SEEK_FLAG_SNAP_BEFORE);
  gate_ = Gate::kSeekSent;
  // start_s counts from the presentation start; the seek is in stream time.
  if (gst_element_seek(uri_, 1.0, GST_FORMAT_TIME, flags, GST_SEEK_TYPE_SET,
                       clock_->seek_position_ns(start_s_), GST_SEEK_TYPE_NONE, 0) == FALSE) {
    // A source that cannot seek is analysed from its start: frames before start_s are kept
    // anyway (windows upsert).
    gate_ = Gate::kOpen;
  }
}

std::string SlotBin::decoders() const {
  std::lock_guard<std::mutex> lock(mu_);
  std::string out;
  for (const auto& d : decoders_) {
    out += (out.empty() ? "" : "+") + d;
  }
  return out;
}

void SlotBin::on_pad_added(GstElement* /*src*/, GstPad* pad, gpointer self) {
  auto* s = static_cast<SlotBin*>(self);
  GstCaps* caps = gst_pad_get_current_caps(pad);
  if (caps == nullptr) {
    caps = gst_pad_query_caps(pad, nullptr);
  }
  const GstStructure* st = gst_caps_get_structure(caps, 0);
  if (st != nullptr && g_str_has_prefix(gst_structure_get_name(st), "video/") != FALSE) {
    GstPad* sink = gst_element_get_static_pad(s->conv_, "sink");
    if (gst_pad_is_linked(sink) == FALSE) {
      gst_pad_link(pad, sink);
    }
    gst_object_unref(sink);
  }
  gst_caps_unref(caps);
}

void SlotBin::on_deep_element_added(GstBin* /*bin*/, GstBin* /*sub*/, GstElement* element,
                                    gpointer self) {
  GstElementFactory* factory = gst_element_get_factory(element);
  if (factory == nullptr) {
    return;
  }
  const gchar* klass = gst_element_factory_get_metadata(factory, GST_ELEMENT_METADATA_KLASS);
  if (klass == nullptr) {
    return;
  }
  auto* s = static_cast<SlotBin*>(self);
  if (std::strstr(klass, "Demuxer") != nullptr) {
    // Every stream of the file, the sound too (the slot never decodes it), sets the start times
    // count from.
    watch_stream_starts(element, s->clock_);
    return;
  }
  if (std::strstr(klass, "Video") == nullptr) {
    return;
  }
  if (std::strstr(klass, "Parser") != nullptr) {
    // decodebin adds the parser before linking it, so the probe sees its first CAPS event.
    GstPad* sink = gst_element_get_static_pad(element, "sink");
    if (sink != nullptr) {
      gst_pad_add_probe(sink, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM, &SlotBin::container_probe, s,
                        nullptr);
      gst_object_unref(sink);
    }
    return;
  }
  if (std::strstr(klass, "Decoder") == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(s->mu_);
  s->decoders_.emplace_back(GST_OBJECT_NAME(factory));
}

GstPadProbeReturn SlotBin::container_probe(GstPad* /*pad*/, GstPadProbeInfo* info, gpointer self) {
  GstEvent* ev = GST_PAD_PROBE_INFO_EVENT(info);
  if (ev == nullptr || GST_EVENT_TYPE(ev) != GST_EVENT_CAPS) {
    return GST_PAD_PROBE_OK;
  }
  GstCaps* caps = nullptr;
  gst_event_parse_caps(ev, &caps);
  auto* s = static_cast<SlotBin*>(self);
  std::lock_guard<std::mutex> lock(s->mu_);
  s->container_ = size_of_caps(caps);
  return GST_PAD_PROBE_OK;
}

void SlotBin::fit_to_container_caps(GstEvent* caps_event) {
  GstCaps* decoded = nullptr;
  gst_event_parse_caps(caps_event, &decoded);
  FrameSize container;
  {
    std::lock_guard<std::mutex> lock(mu_);
    container = container_;
  }
  const std::optional<ContainerFit> fit =
      fit_to_container(size_of_caps(decoded), container, rotation_deg_);
  const auto same = [](const std::optional<ContainerFit>& a, const std::optional<ContainerFit>& b) {
    return a.has_value() == b.has_value() &&
           (!a || (a->crop.width == b->crop.width && a->crop.height == b->crop.height));
  };
  if (same(fit, fit_)) {
    return;
  }
  fit_ = fit;
  // "0:0:0:0", nvvideoconvert's default, is no crop.
  const FrameSize crop = fit ? fit->crop : FrameSize{};
  const std::string rect = "0:0:" + std::to_string(crop.width) + ":" + std::to_string(crop.height);
  g_object_set(conv_, "src-crop", rect.c_str(), nullptr);
  GstCaps* out = gst_caps_from_string(kSlotCaps);
  if (fit) {
    gst_caps_set_simple(out, "width", G_TYPE_INT, static_cast<gint>(fit->shown.width), "height",
                        G_TYPE_INT, static_cast<gint>(fit->shown.height), nullptr);
  }
  g_object_set(caps_, "caps", out, nullptr);
  gst_caps_unref(out);
}

GstPadProbeReturn SlotBin::gate_probe(GstPad* /*pad*/, GstPadProbeInfo* info, gpointer self) {
  return static_cast<SlotBin*>(self)->gate(info);
}

GstPadProbeReturn SlotBin::gate(GstPadProbeInfo* info) {
  const bool is_buffer = (GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) != 0;
  if (!is_buffer) {
    GstEvent* ev = GST_PAD_PROBE_INFO_EVENT(info);
    if (ev != nullptr && GST_EVENT_TYPE(ev) == GST_EVENT_SEGMENT) {
      const GstSegment* segment = nullptr;
      gst_event_parse_segment(ev, &segment);
      clock_->set_segment(*segment);
    } else if (ev != nullptr && GST_EVENT_TYPE(ev) == GST_EVENT_CAPS) {
      fit_to_container_caps(ev);
    }
  }
  Gate g = gate_.load();
  if (g == Gate::kRefused) {
    return is_buffer ? GST_PAD_PROBE_DROP : GST_PAD_PROBE_OK;
  }
  if (is_buffer && (g == Gate::kFirstBuffer || g == Gate::kSeekPending)) {
    // decodebin plugs the decoder before data flows, so the list is complete here.
    std::vector<std::string> decoders;
    {
      std::lock_guard<std::mutex> lock(mu_);
      decoders = decoders_;
    }
    bool nvdec_only = !decoders.empty();
    for (const auto& d : decoders) {
      nvdec_only = nvdec_only && d == kNvdecDecoder;
    }
    if (!nvdec_only) {
      gate_ = Gate::kRefused;
      std::string names;
      for (const auto& d : decoders) {
        names += (names.empty() ? "" : "+") + d;
      }
      listener_->on_decoder_refused(slot_, generation_, names);
      return GST_PAD_PROBE_DROP;
    }
    if (g == Gate::kFirstBuffer) {
      gate_ = Gate::kOpen;
      return GST_PAD_PROBE_OK;
    }
    gate_ = Gate::kSeekScheduled;
    listener_->on_seek_due(slot_, generation_);
    return GST_PAD_PROBE_DROP;
  }
  if (g == Gate::kOpen || g == Gate::kFirstBuffer) {
    return GST_PAD_PROBE_OK;
  }
  // A resume in progress: hold data, keep the seek's flushes inside the bin, open on the new
  // segment.
  if (is_buffer) {
    return GST_PAD_PROBE_DROP;
  }
  GstEvent* ev = GST_PAD_PROBE_INFO_EVENT(info);
  if (ev != nullptr) {
    const GstEventType type = GST_EVENT_TYPE(ev);
    if (type == GST_EVENT_FLUSH_START || type == GST_EVENT_FLUSH_STOP) {
      return GST_PAD_PROBE_DROP;
    }
    if (type == GST_EVENT_SEGMENT && g == Gate::kSeekSent) {
      gate_ = Gate::kOpen;
    }
  }
  return GST_PAD_PROBE_OK;
}

}  // namespace op::video_engine
