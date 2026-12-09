// The tracker capture's reads from DeepStream's meta (core/tracker_capture.hpp has the line).
//
// - the detections entering the tracker: a probe on the nvtracker element's sink pad reads each
//   frame's object meta before the tracker rewrites it (it sets object_id and may replace the box);
// - the tracker's own lists, after it: NVDS_TRACKER_SHADOW_LIST_META (targets held in shadow mode,
//   switched on by `outputShadowTracks: 1`) and NVDS_TRACKER_TERMINATED_LIST_META (ended targets,
//   `outputTerminatedTracks: 1`), both batch user meta of NvDsTargetMiscDataBatch
//   (sources/includes/nvds_tracker_meta.h; Gst-nvtracker, "Miscellaneous Data Output");
// - each object's tracker_confidence (NvDsObjectMeta, nvdsmeta.h).
#pragma once

#include <gst/gst.h>

#include <cstdint>
#include <map>
#include <vector>

#include "core/tracker_capture.hpp"
#include "nvdsmeta.h"
#include "pipeline/meta_reader.hpp"

namespace op::video_engine {

// Adds the probe to `tracker`'s sink pad; the store must outlive the pipeline.
void attach_tracker_input_probe(GstElement* tracker, InputStore* store);

// The tracker's lists of one batch by slot (the meta's streamID is the mux pad index).
struct TrackerLists {
  std::map<std::uint32_t, std::vector<TargetSnapshot>> shadow;
  std::map<std::uint32_t, std::vector<TargetSnapshot>> terminated;
};

TrackerLists read_tracker_lists(NvDsBatchMeta* batch);

// Everything the capture adds to one frame. The slot's shadow and terminated lists go to its first
// frame of the batch (the lists are per stream, not per frame); the detections are taken from the
// store, so a frame is captured once.
CaptureExtras capture_extras_for(const SlotFrame& frame, TrackerLists& lists, InputStore& inputs);

}  // namespace op::video_engine
