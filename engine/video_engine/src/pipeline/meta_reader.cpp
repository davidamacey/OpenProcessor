#include "pipeline/meta_reader.hpp"

#include "nvds_tracker_meta.h"

namespace op::video_engine {

bool is_host_memory(NvBufSurfaceMemType type) {
  return type == NVBUF_MEM_SYSTEM || type == NVBUF_MEM_CUDA_PINNED ||
         type == NVBUF_MEM_CUDA_UNIFIED;
}

namespace {

ObjectObs object_of(const NvDsObjectMeta& om) {
  ObjectObs o;
  o.target_id = om.object_id;
  o.parent_target_id = om.parent != nullptr ? om.parent->object_id : kUntracked;
  o.detector = om.unique_component_id;
  o.class_id = om.class_id;
  o.left = om.rect_params.left;
  o.top = om.rect_params.top;
  o.width = om.rect_params.width;
  o.height = om.rect_params.height;
  o.confidence = om.confidence;
  return o;
}

}  // namespace

BatchRead read_batch(NvDsBatchMeta* batch, const NvBufSurface* surface,
                     const StreamTimeOf& stream_time_s) {
  BatchRead out;
  if (batch == nullptr) {
    return out;
  }
  std::map<std::uint32_t, std::size_t> first_frame_of_slot;
  for (NvDsMetaList* l = batch->frame_meta_list; l != nullptr; l = l->next) {
    auto* fm = static_cast<NvDsFrameMeta*>(l->data);
    SlotFrame sf;
    sf.slot = fm->pad_index;
    sf.meta = fm;
    FrameObs& f = sf.frame;
    f.t_s = stream_time_s(sf.slot, fm->buf_pts);
    f.inferred = fm->bInferDone != FALSE;
    f.size = FrameSize{fm->source_frame_width, fm->source_frame_height};
    if (surface != nullptr && fm->batch_id < surface->numFilled) {
      const NvBufSurfaceParams& p = surface->surfaceList[fm->batch_id];
      f.size = FrameSize{p.width, p.height};
      if (is_host_memory(surface->memType)) {
        f.host_frame_bytes = p.dataSize;
      }
    }
    for (NvDsMetaList* lo = fm->obj_meta_list; lo != nullptr; lo = lo->next) {
      f.objects.push_back(object_of(*static_cast<NvDsObjectMeta*>(lo->data)));
    }
    first_frame_of_slot.emplace(sf.slot, out.frames.size());
    out.frames.push_back(std::move(sf));
  }
  for (NvDsMetaList* l = batch->batch_user_meta_list; l != nullptr; l = l->next) {
    auto* um = static_cast<NvDsUserMeta*>(l->data);
    if (um == nullptr || um->base_meta.meta_type != NVDS_TRACKER_TERMINATED_LIST_META) {
      continue;
    }
    const auto* misc = static_cast<const NvDsTargetMiscDataBatch*>(um->user_meta_data);
    if (misc == nullptr) {
      continue;
    }
    for (std::uint32_t si = 0; si < misc->numFilled; ++si) {
      const NvDsTargetMiscDataStream& stream = misc->list[si];
      const auto at = first_frame_of_slot.find(stream.streamID);
      for (std::uint32_t oi = 0; oi < stream.numFilled; ++oi) {
        const std::uint64_t id = stream.list[oi].uniqueId;
        if (at != first_frame_of_slot.end()) {
          out.frames[at->second].frame.terminated.push_back(id);
        } else {
          out.terminated_without_frame[stream.streamID].push_back(id);
        }
      }
    }
  }
  return out;
}

}  // namespace op::video_engine
