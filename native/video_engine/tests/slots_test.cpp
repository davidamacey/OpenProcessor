// The slot bins' error sorting (the RV5 codec matrix's GStreamer errors) and the bin naming.
#include "pipeline/slots.hpp"

#include <gst/gst.h>
#include <gtest/gtest.h>

namespace op::video_engine {
namespace {

SourceFault fault(GQuark domain, gint code, const char* debug) {
  GError* e = g_error_new_literal(domain, code, "message");
  const SourceFault f = source_fault_of(e, debug);
  g_error_free(e);
  return f;
}

TEST(SlotFaults, SortTheCodecMatrixErrors) {
  // ProRes: uridecodebin "Your GStreamer installation is missing a plug-in."
  EXPECT_EQ(fault(GST_CORE_ERROR, GST_CORE_ERROR_MISSING_PLUGIN, "no suitable plugins found"),
            SourceFault::kMissingPlugin);
  // A missing moov, or a video track dropped as a "preview": qtdemux, same debug text.
  EXPECT_EQ(fault(GST_STREAM_ERROR, GST_STREAM_ERROR_DEMUX,
                  "../gst/isomp4/qtdemux.c(512): gst_qtdemux_post_no_playable_stream_error (): "
                  "/GstQTDemux:qtdemux0:\nno known streams found"),
            SourceFault::kNoPlayableStream);
  // A truncated moov: "This file is incomplete and cannot be played."
  EXPECT_EQ(fault(GST_STREAM_ERROR, GST_STREAM_ERROR_DEMUX,
                  "We got less than expected (received 746, wanted 1492, offset 196805)"),
            SourceFault::kDemux);
  // Not a video: decodebin "This appears to be a text file".
  EXPECT_EQ(fault(GST_STREAM_ERROR, GST_STREAM_ERROR_WRONG_TYPE,
                  "decodebin cannot decode plain text files"),
            SourceFault::kNotAVideo);
  EXPECT_EQ(fault(GST_STREAM_ERROR, GST_STREAM_ERROR_DECODE, ""), SourceFault::kDecode);
  EXPECT_EQ(fault(GST_RESOURCE_ERROR, GST_RESOURCE_ERROR_READ, ""), SourceFault::kOther);
  EXPECT_EQ(source_fault_of(nullptr, ""), SourceFault::kOther);
}

TEST(SlotFaults, AMessageFindsItsSlotThroughItsAncestors) {
  gst_init(nullptr, nullptr);
  GstElement* bin = gst_bin_new("slot12-345");
  GstElement* inner = gst_bin_new("decodebin0");
  GstElement* leaf = gst_element_factory_make("identity", "qtdemux0");
  ASSERT_NE(leaf, nullptr);
  gst_bin_add(GST_BIN(inner), leaf);
  gst_bin_add(GST_BIN(bin), inner);
  std::uint32_t slot = 0;
  std::uint64_t generation = 0;
  EXPECT_TRUE(slot_of_object(GST_OBJECT(leaf), &slot, &generation));
  EXPECT_EQ(slot, 12U);
  EXPECT_EQ(generation, 345U);
  GstElement* other = gst_bin_new("slotless");
  EXPECT_FALSE(slot_of_object(GST_OBJECT(other), &slot, &generation));
  gst_object_unref(other);
  gst_object_unref(bin);
}

}  // namespace
}  // namespace op::video_engine
