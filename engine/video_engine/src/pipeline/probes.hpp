// The probe at the end of the chain and the still encoder.
//
// The sink pad of the fakesink sees every batch after the detectors and the tracker, and the
// mux's per-source events: GST_NVEVENT_STREAM_EOS (a slot's file ended; every frame of it has
// passed) and GST_NVEVENT_PAD_DELETED (a slot's mux pad was released; the slot may take the next
// video). Events: sources/includes/gst-nvevent.h.
//
// Stills are whole frames JPEG-encoded by the object encoder (nvds_obj_encode.h, isFrame = 1, as
// NVIDIA's deepstream-image-meta-test sample does), read back from the frame's
// NVDS_CROP_IMAGE_META user meta. On a discrete GPU the encoder converts the surface to RGB on the
// GPU into a pinned or unified scratch buffer and libjpeg encodes it at 4:2:0 on the CPU
// (sources/libs/nvll_batch_jpeg_encode/nvds_obj_encode_dgpu.c, jpeg_set_defaults then
// jpeg_set_quality); the chroma subsampling is not a parameter. The frame is already cropped and
// upright, so the still is the displayed frame at its own size.
#pragma once

#include <gst/gst.h>

#include <cstdint>
#include <string>
#include <vector>

#include "core/window_builder.hpp"
#include "nvbufsurface.h"
#include "nvdsmeta.h"

// nvds_obj_encode.h uses the meta types without including nvdsmeta.h.
#include "nvds_obj_encode.h"

namespace op::video_engine {

class BatchListener {
 public:
  BatchListener() = default;
  BatchListener(const BatchListener&) = delete;
  BatchListener& operator=(const BatchListener&) = delete;
  BatchListener(BatchListener&&) = delete;
  BatchListener& operator=(BatchListener&&) = delete;
  virtual ~BatchListener() = default;

  virtual void on_batch(GstBuffer* buffer) = 0;
  virtual void on_stream_eos(std::uint32_t slot) = 0;
  virtual void on_pad_deleted(std::uint32_t slot) = 0;
};

// Adds the probe to `sink`'s sink pad; the listener must outlive the pipeline.
void attach_sink_probe(GstElement* sink, BatchListener* listener);

// A still above this size is skipped and counted (stills_skipped).
inline constexpr std::uint64_t kMaxStillBytes = 8ULL * 1024 * 1024;

struct EncodedStill {
  StillOutcome outcome = StillOutcome::kNone;
  std::string jpeg;
};

class StillEncoder {
 public:
  StillEncoder(int gpu_id, int quality, std::uint64_t max_bytes = kMaxStillBytes);
  StillEncoder(const StillEncoder&) = delete;
  StillEncoder& operator=(const StillEncoder&) = delete;
  StillEncoder(StillEncoder&&) = delete;
  StillEncoder& operator=(StillEncoder&&) = delete;
  ~StillEncoder();

  // One result per frame of `frames` (frames of the batch held in `surface`).
  std::vector<EncodedStill> encode(NvBufSurface* surface,
                                   const std::vector<NvDsFrameMeta*>& frames);

 private:
  NvDsObjEncCtxHandle ctx_ = nullptr;
  int quality_;
  std::uint64_t max_bytes_;
};

}  // namespace op::video_engine
