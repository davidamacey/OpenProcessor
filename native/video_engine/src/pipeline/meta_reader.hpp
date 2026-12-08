// DeepStream's batch meta, read into the core's FrameObs, one per frame of the batch.
//
// Reads: each frame's slot (pad_index, the mux pad sink_<slot>), time (buf_pts, the original PTS,
// turned into seconds from the presentation start by the slot's clock), size (the surface: the
// slot's converter already turned it upright and the mux does not scale), whether the detectors
// ran (bInferDone), its
// objects (target id, the parent of a face of path P, the detector's gie-unique-id, class, box,
// confidence) and the tracker's terminated list (NVDS_TRACKER_TERMINATED_LIST_META, batch user
// meta, streamID = pad_index). A surface in host memory counts its bytes as host frame bytes; on a
// dGPU the chain keeps every frame in device memory, so the count stays 0. Meta API:
// sources/includes/nvdsmeta.h, nvds_tracker_meta.h.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "core/window_builder.hpp"
#include "nvbufsurface.h"
#include "nvdsmeta.h"

namespace op::video_engine {

struct SlotFrame {
  std::uint32_t slot = 0;
  FrameObs frame;
  NvDsFrameMeta* meta = nullptr;  // for the still encoder
};

struct BatchRead {
  std::vector<SlotFrame> frames;
  // Terminated targets of a slot with no frame in this batch: carried to its next frame.
  std::map<std::uint32_t, std::vector<std::uint64_t>> terminated_without_frame;
};

// Stream time, in seconds, of a buffer PTS (nanoseconds) of a slot.
using StreamTimeOf = std::function<double(std::uint32_t slot, std::uint64_t pts_ns)>;

// `surface` may be null (frame sizes then come from the frame meta). Every time in the result is
// made here, once, by `stream_time_s`.
BatchRead read_batch(NvDsBatchMeta* batch, const NvBufSurface* surface,
                     const StreamTimeOf& stream_time_s);

// True for memory a CPU reads directly.
bool is_host_memory(NvBufSurfaceMemType type);

}  // namespace op::video_engine
