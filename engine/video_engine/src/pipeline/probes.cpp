#include "pipeline/probes.hpp"

#include "gst-nvevent.h"

namespace op::video_engine {

namespace {

GstPadProbeReturn sink_probe(GstPad* /*pad*/, GstPadProbeInfo* info, gpointer data) {
  auto* listener = static_cast<BatchListener*>(data);
  if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM) != 0) {
    GstEvent* ev = GST_PAD_PROBE_INFO_EVENT(info);
    const auto type = static_cast<int>(GST_EVENT_TYPE(ev));
    guint source = 0;
    if (type == static_cast<int>(GST_NVEVENT_STREAM_EOS)) {
      gst_nvevent_parse_stream_eos(ev, &source);
      listener->on_stream_eos(source);
    } else if (type == static_cast<int>(GST_NVEVENT_PAD_DELETED)) {
      gst_nvevent_parse_pad_deleted(ev, &source);
      listener->on_pad_deleted(source);
    }
    return GST_PAD_PROBE_OK;
  }
  if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) != 0) {
    listener->on_batch(GST_PAD_PROBE_INFO_BUFFER(info));
  }
  return GST_PAD_PROBE_OK;
}

}  // namespace

void attach_sink_probe(GstElement* sink, BatchListener* listener) {
  GstPad* pad = gst_element_get_static_pad(sink, "sink");
  gst_pad_add_probe(
      pad,
      static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM),
      &sink_probe, listener, nullptr);
  gst_object_unref(pad);
}

StillEncoder::StillEncoder(int gpu_id, int quality, std::uint64_t max_bytes)
    : ctx_(nvds_obj_enc_create_context(gpu_id)), quality_(quality), max_bytes_(max_bytes) {}

StillEncoder::~StillEncoder() {
  if (ctx_ != nullptr) {
    nvds_obj_enc_destroy_context(ctx_);
  }
}

std::vector<EncodedStill> StillEncoder::encode(NvBufSurface* surface,
                                               const std::vector<NvDsFrameMeta*>& frames) {
  std::vector<EncodedStill> out(frames.size());
  if (ctx_ == nullptr || surface == nullptr || frames.empty()) {
    for (auto& r : out) {
      r.outcome = StillOutcome::kSkipped;
    }
    return out;
  }
  std::vector<bool> queued(frames.size(), false);
  for (std::size_t i = 0; i < frames.size(); ++i) {
    NvDsObjEncUsrArgs args{};
    args.isFrame = true;
    args.saveImg = false;
    args.attachUsrMeta = true;
    args.scaleImg = false;
    args.quality = quality_;
    queued[i] = nvds_obj_enc_process(ctx_, &args, surface, nullptr, frames[i]);
  }
  nvds_obj_enc_finish(ctx_);
  for (std::size_t i = 0; i < frames.size(); ++i) {
    out[i].outcome = StillOutcome::kSkipped;
    if (!queued[i]) {
      continue;
    }
    for (NvDsMetaList* l = frames[i]->frame_user_meta_list; l != nullptr; l = l->next) {
      auto* um = static_cast<NvDsUserMeta*>(l->data);
      if (um == nullptr || um->base_meta.meta_type != NVDS_CROP_IMAGE_META) {
        continue;
      }
      const auto* enc = static_cast<const NvDsObjEncOutParams*>(um->user_meta_data);
      if (enc != nullptr && enc->outBuffer != nullptr && enc->outLen > 0 &&
          enc->outLen <= max_bytes_) {
        out[i].outcome = StillOutcome::kEncoded;
        out[i].jpeg.assign(reinterpret_cast<const char*>(enc->outBuffer), enc->outLen);
      }
      break;
    }
  }
  return out;
}

}  // namespace op::video_engine
