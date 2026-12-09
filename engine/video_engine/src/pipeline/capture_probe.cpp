#include "pipeline/capture_probe.hpp"

#include <utility>

#include "gstnvdsmeta.h"
#include "nvds_tracker_meta.h"

namespace op::video_engine {

namespace {

GstPadProbeReturn input_probe(GstPad* /*pad*/, GstPadProbeInfo* info, gpointer data) {
  auto* store = static_cast<InputStore*>(data);
  if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) == 0) {
    return GST_PAD_PROBE_OK;
  }
  NvDsBatchMeta* batch = gst_buffer_get_nvds_batch_meta(GST_PAD_PROBE_INFO_BUFFER(info));
  if (batch == nullptr) {
    return GST_PAD_PROBE_OK;
  }
  for (NvDsMetaList* l = batch->frame_meta_list; l != nullptr; l = l->next) {
    const auto* fm = static_cast<const NvDsFrameMeta*>(l->data);
    std::vector<TrackerInput> detections;
    for (NvDsMetaList* lo = fm->obj_meta_list; lo != nullptr; lo = lo->next) {
      const auto* om = static_cast<const NvDsObjectMeta*>(lo->data);
      TrackerInput d;
      d.detector = om->unique_component_id;
      d.class_id = om->class_id;
      d.left = om->rect_params.left;
      d.top = om->rect_params.top;
      d.width = om->rect_params.width;
      d.height = om->rect_params.height;
      d.confidence = om->confidence;
      detections.push_back(d);
    }
    store->put(fm->pad_index, fm->buf_pts, std::move(detections));
  }
  return GST_PAD_PROBE_OK;
}

// The last record of a target in the tracker's misc data.
TargetSnapshot last_record_of(const NvDsTargetMiscDataObject& object) {
  TargetSnapshot t;
  t.id = object.uniqueId;
  t.class_id = object.classId;
  if (object.list == nullptr || object.numObj == 0) {
    return t;
  }
  const NvDsTargetMiscDataFrame& f = object.list[object.numObj - 1];
  t.left = f.tBbox.left;
  t.top = f.tBbox.top;
  t.width = f.tBbox.width;
  t.height = f.tBbox.height;
  t.confidence = f.confidence;
  t.age = f.age;
  t.state = static_cast<int>(f.trackerState);
  t.visibility = f.visibility;
  t.frame_num = f.frameNum;
  return t;
}

void read_list(const NvDsTargetMiscDataBatch& misc,
               std::map<std::uint32_t, std::vector<TargetSnapshot>>* out) {
  for (std::uint32_t si = 0; si < misc.numFilled; ++si) {
    const NvDsTargetMiscDataStream& stream = misc.list[si];
    for (std::uint32_t oi = 0; oi < stream.numFilled; ++oi) {
      (*out)[stream.streamID].push_back(last_record_of(stream.list[oi]));
    }
  }
}

}  // namespace

void attach_tracker_input_probe(GstElement* tracker, InputStore* store) {
  GstPad* pad = gst_element_get_static_pad(tracker, "sink");
  gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, &input_probe, store, nullptr);
  gst_object_unref(pad);
}

TrackerLists read_tracker_lists(NvDsBatchMeta* batch) {
  TrackerLists out;
  if (batch == nullptr) {
    return out;
  }
  for (NvDsMetaList* l = batch->batch_user_meta_list; l != nullptr; l = l->next) {
    const auto* um = static_cast<const NvDsUserMeta*>(l->data);
    if (um == nullptr || um->user_meta_data == nullptr) {
      continue;
    }
    const auto* misc = static_cast<const NvDsTargetMiscDataBatch*>(um->user_meta_data);
    if (um->base_meta.meta_type == NVDS_TRACKER_SHADOW_LIST_META) {
      read_list(*misc, &out.shadow);
    } else if (um->base_meta.meta_type == NVDS_TRACKER_TERMINATED_LIST_META) {
      read_list(*misc, &out.terminated);
    }
  }
  return out;
}

CaptureExtras capture_extras_for(const SlotFrame& frame, TrackerLists& lists, InputStore& inputs) {
  CaptureExtras extras;
  if (frame.meta == nullptr) {
    return extras;
  }
  if (auto detections = inputs.take(frame.slot, frame.meta->buf_pts)) {
    extras.detections = std::move(*detections);
  }
  for (NvDsMetaList* lo = frame.meta->obj_meta_list; lo != nullptr; lo = lo->next) {
    extras.tracker_confidence.push_back(
        static_cast<const NvDsObjectMeta*>(lo->data)->tracker_confidence);
  }
  if (const auto it = lists.shadow.find(frame.slot); it != lists.shadow.end()) {
    extras.shadow = std::move(it->second);
    lists.shadow.erase(it);
  }
  if (const auto it = lists.terminated.find(frame.slot); it != lists.terminated.end()) {
    extras.terminated = std::move(it->second);
    lists.terminated.erase(it);
  }
  return extras;
}

}  // namespace op::video_engine
