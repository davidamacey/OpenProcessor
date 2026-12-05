// The meta reader on a batch built with DeepStream's meta API (no GPU, no pipeline).
#include "pipeline/meta_reader.hpp"

#include <gtest/gtest.h>

#include <memory>

#include "nvds_tracker_meta.h"

namespace op::video_engine {
namespace {

struct Batch {
  NvDsBatchMeta* meta = nvds_create_batch_meta(4);
  ~Batch() { nvds_destroy_batch_meta(meta); }
  Batch() = default;
  Batch(const Batch&) = delete;
  Batch& operator=(const Batch&) = delete;
  Batch(Batch&&) = delete;
  Batch& operator=(Batch&&) = delete;

  NvDsFrameMeta* frame(guint pad, guint64 pts, bool inferred) {
    NvDsFrameMeta* f = nvds_acquire_frame_meta_from_pool(meta);
    f->pad_index = pad;
    f->source_id = pad;
    f->buf_pts = pts;
    f->bInferDone = inferred ? TRUE : FALSE;
    f->source_frame_width = 1080;
    f->source_frame_height = 1920;
    nvds_add_frame_meta_to_batch(meta, f);
    return f;
  }

  NvDsObjectMeta* object(NvDsFrameMeta* f, guint64 id, int gie, int cls, NvDsObjectMeta* parent) {
    NvDsObjectMeta* o = nvds_acquire_obj_meta_from_pool(meta);
    o->object_id = id;
    o->unique_component_id = gie;
    o->class_id = cls;
    o->rect_params.left = 10;
    o->rect_params.top = 20;
    o->rect_params.width = 30;
    o->rect_params.height = 40;
    o->confidence = 0.75F;
    nvds_add_obj_meta_to_frame(f, o, parent);
    return o;
  }
};

double raw_seconds(std::uint32_t /*slot*/, std::uint64_t pts_ns) {
  return static_cast<double>(pts_ns) / 1e9;
}

TEST(MetaReader, ReadsFramesObjectsParentsAndTheTerminatedList) {
  Batch b;
  NvDsFrameMeta* f0 = b.frame(3, 2'500'000'000ULL, true);
  NvDsObjectMeta* person = b.object(f0, 42, 1, 0, nullptr);
  b.object(f0, UNTRACKED_OBJECT_ID, 2, 0, person);
  b.frame(5, 1'000'000'000ULL, false);

  NvDsTargetMiscDataObject ended[2]{};
  ended[0].uniqueId = 41;
  ended[1].uniqueId = 7;
  NvDsTargetMiscDataStream streams[2]{};
  streams[0].streamID = 3;
  streams[0].list = &ended[0];
  streams[0].numFilled = 1;
  streams[1].streamID = 9;  // no frame of slot 9 in this batch
  streams[1].list = &ended[1];
  streams[1].numFilled = 1;
  NvDsTargetMiscDataBatch misc{};
  misc.list = streams;
  misc.numFilled = 2;
  NvDsUserMeta* um = nvds_acquire_user_meta_from_pool(b.meta);
  um->user_meta_data = &misc;
  um->base_meta.meta_type = NVDS_TRACKER_TERMINATED_LIST_META;
  nvds_add_user_meta_to_batch(b.meta, um);

  const BatchRead read = read_batch(b.meta, nullptr, raw_seconds);
  um->user_meta_data = nullptr;  // the batch owns nothing of `misc`

  ASSERT_EQ(read.frames.size(), 2U);
  const SlotFrame& a = read.frames[0];
  EXPECT_EQ(a.slot, 3U);
  EXPECT_DOUBLE_EQ(a.frame.t_s, 2.5);
  EXPECT_TRUE(a.frame.inferred);
  EXPECT_EQ(a.frame.size.width, 1080U);
  EXPECT_EQ(a.frame.size.height, 1920U);
  ASSERT_EQ(a.frame.objects.size(), 2U);
  // The meta API keeps its own list order; find the boxes by detector.
  const auto& o0 = a.frame.objects[0];
  const ObjectObs& body = o0.detector == 1 ? o0 : a.frame.objects[1];
  const ObjectObs& face = o0.detector == 1 ? a.frame.objects[1] : o0;
  EXPECT_EQ(body.target_id, 42U);
  EXPECT_EQ(body.parent_target_id, kUntracked);
  EXPECT_EQ(face.detector, 2);
  EXPECT_EQ(face.target_id, kUntracked);
  EXPECT_EQ(face.parent_target_id, 42U);
  EXPECT_FLOAT_EQ(face.confidence, 0.75F);
  ASSERT_EQ(a.frame.terminated.size(), 1U);
  EXPECT_EQ(a.frame.terminated[0], 41U);
  EXPECT_EQ(a.frame.host_frame_bytes, 0U);
  EXPECT_FALSE(read.frames[1].frame.inferred);
  ASSERT_EQ(read.terminated_without_frame.count(9), 1U);
  EXPECT_EQ(read.terminated_without_frame.at(9).front(), 7U);
}

TEST(MetaReader, EveryTimeIsTheSlotsStreamTimeOfTheOriginalPts) {
  Batch b;
  b.frame(1, 2'000'000'000ULL, true);
  b.frame(2, 2'000'000'000ULL, true);
  const BatchRead read = read_batch(b.meta, nullptr, [](std::uint32_t slot, std::uint64_t pts) {
    // Slot 1's stream starts 0.5 s into its buffer times, slot 2's at zero.
    return static_cast<double>(pts) / 1e9 - (slot == 1 ? 0.5 : 0.0);
  });
  ASSERT_EQ(read.frames.size(), 2U);
  EXPECT_DOUBLE_EQ(read.frames[0].frame.t_s, 1.5);
  EXPECT_DOUBLE_EQ(read.frames[1].frame.t_s, 2.0);
}

TEST(MetaReader, HostMemoryCountsAsHostFrameBytes) {
  EXPECT_TRUE(is_host_memory(NVBUF_MEM_SYSTEM));
  EXPECT_TRUE(is_host_memory(NVBUF_MEM_CUDA_PINNED));
  EXPECT_FALSE(is_host_memory(NVBUF_MEM_CUDA_DEVICE));

  Batch b;
  NvDsFrameMeta* f = b.frame(0, 0, true);
  f->batch_id = 0;
  NvBufSurfaceParams params{};
  params.width = 320;
  params.height = 240;
  params.dataSize = 115200;
  NvBufSurface surface{};
  surface.numFilled = 1;
  surface.batchSize = 1;
  surface.memType = NVBUF_MEM_SYSTEM;
  surface.surfaceList = &params;
  const BatchRead read = read_batch(b.meta, &surface, raw_seconds);
  ASSERT_EQ(read.frames.size(), 1U);
  EXPECT_EQ(read.frames[0].frame.host_frame_bytes, 115200U);
  EXPECT_EQ(read.frames[0].frame.size.width, 320U);
}

}  // namespace
}  // namespace op::video_engine
