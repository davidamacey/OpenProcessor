// The K source slots: one nvurisrcbin bin per video, added to the running pipeline and removed
// when the video ends, so the TensorRT engines are deserialised once per process, not once per
// file (most phone videos run 5 to 60 s; a pipeline per file would spend more time starting than
// analysing). One process per GPU holds K slots: decoding is the ceiling (NVDEC), and one
// process keeps every slot in one batch.
//
//   slot bin "slot<N>-<generation>": nvurisrcbin -> nvvideoconvert (flip-method, src-crop) ->
//   capsfilter (NV12, NVMM; the cropped size when there is a crop) -> ghost src pad -> the mux's
//   request pad sink_<N>
//
// Built with the GStreamer C API on the Service Maker pipeline's GstBin, as run RV5 proved and
// as NVIDIA's runtime source add/delete reference app does
// (https://github.com/NVIDIA/DeepStream/tree/main/src/apps/reference_apps); Service Maker's own
// dynamic sources (nvmultiurisrcbin, SourceManager with nvdsdynamicsrcbin) scale every source to
// one size or stall on a codec change.
//
// Pad probes
// (https://gstreamer.freedesktop.org/documentation/gstreamer/gstpad.html#gst_pad_add_probe):
// - the gate, on the converter's sink pad: at the first buffer checks the decoder decodebin
//   picked (anything but NVDEC is refused before a frame is batched); for a resume, drops data,
//   sends a flushing key-unit seek snapping before start_s to the slot's nvurisrcbin, and keeps
//   that seek's flush events inside the bin until its new segment arrives; hands every SEGMENT
//   event to the slot's StreamClock, which turns buffer PTS into seconds from the presentation
//   start (the demuxer's pads, the sound's too, tell it where that start is);
// - the container size, on the sink pad of the video parser decodebin plugs: the width and height
//   of the demuxer's caps (an MP4 sample entry, a Matroska PixelWidth). At the decoder's CAPS event
//   the gate cuts the decoded frame to that size when fit_to_container says the rest is coding
//   padding (core/box_math.hpp): nvvideoconvert src-crop, applied before the flip, and the
//   capsfilter's width and height so the converter does not scale the crop back up;
// - the brake, on the converter's source pad: a blocking probe while the slot holds more than
//   two undelivered windows, so that slot pauses and the others keep batching.
#pragma once

#include <gst/gst.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "core/box_math.hpp"
#include "core/refusal.hpp"
#include "pipeline/stream_clock.hpp"

namespace op::video_engine {

// What a slot bin tells the pipeline. Called from GStreamer streaming threads.
class SlotListener {
 public:
  SlotListener() = default;
  SlotListener(const SlotListener&) = delete;
  SlotListener& operator=(const SlotListener&) = delete;
  SlotListener(SlotListener&&) = delete;
  SlotListener& operator=(SlotListener&&) = delete;
  virtual ~SlotListener() = default;

  // The first buffer reached the slot's converter, decoded by `decoders` (the decoder elements
  // decodebin plugged, in order), and was held back because one is not NVDEC.
  virtual void on_decoder_refused(std::uint32_t slot, std::uint64_t generation,
                                  const std::string& decoders) = 0;

  // A resume's first buffer arrived: call seek() on this slot from the main loop.
  virtual void on_seek_due(std::uint32_t slot, std::uint64_t generation) = 0;
};

// Sorts a source error into the core's faults (the RV5 codec matrix).
SourceFault source_fault_of(const GError* error, const std::string& debug);

// The slot a bus message came from: the number in the name of its "slot<N>-<gen>" ancestor.
bool slot_of_object(GstObject* object, std::uint32_t* slot, std::uint64_t* generation);

class SlotBin {
 public:
  // Builds the bin for `path`, adds it to `pipeline`, links it to the mux pad sink_<slot> and
  // starts it. `clock` (reset here, and outliving the bin) receives the stream's segments. Returns
  // null (and removes what it added) when an element is missing or a link fails.
  static std::unique_ptr<SlotBin> start(GstElement* pipeline, GstElement* mux, std::uint32_t slot,
                                        std::uint64_t generation, const std::string& path,
                                        int rotation_deg, double start_s, int gpu_id,
                                        StreamClock* clock, SlotListener* listener);

  SlotBin(const SlotBin&) = delete;
  SlotBin& operator=(const SlotBin&) = delete;
  SlotBin(SlotBin&&) = delete;
  SlotBin& operator=(SlotBin&&) = delete;
  ~SlotBin();

  // Stops the bin and releases its mux pad; the mux then sends GST_NVEVENT_PAD_DELETED for the
  // slot downstream. Call from the main loop.
  void remove();

  // Pauses or resumes this slot's frames (backpressure). Any thread.
  void brake(bool on);

  // The seek of a resume, from the main loop (scheduled by the gate).
  void seek();

  [[nodiscard]] std::string decoders() const;

 private:
  SlotBin() = default;

  enum class Gate : std::uint8_t {
    kFirstBuffer,
    kSeekPending,
    kSeekScheduled,
    kSeekSent,
    kOpen,
    kRefused
  };

  static GstPadProbeReturn gate_probe(GstPad* pad, GstPadProbeInfo* info, gpointer self);
  static void on_pad_added(GstElement* src, GstPad* pad, gpointer self);
  static void on_deep_element_added(GstBin* bin, GstBin* sub, GstElement* element, gpointer self);
  static GstPadProbeReturn container_probe(GstPad* pad, GstPadProbeInfo* info, gpointer self);
  GstPadProbeReturn gate(GstPadProbeInfo* info);
  // At the decoder's CAPS event, on the converter's streaming thread, before the converter sees it.
  void fit_to_container_caps(GstEvent* caps_event);

  GstElement* pipeline_ = nullptr;
  GstElement* mux_ = nullptr;
  GstElement* bin_ = nullptr;
  GstElement* uri_ = nullptr;
  GstElement* conv_ = nullptr;
  GstElement* caps_ = nullptr;
  GstPad* mux_pad_ = nullptr;
  std::uint32_t slot_ = 0;
  std::uint64_t generation_ = 0;
  double start_s_ = 0.0;
  int rotation_deg_ = 0;
  StreamClock* clock_ = nullptr;
  SlotListener* listener_ = nullptr;
  std::atomic<Gate> gate_{Gate::kFirstBuffer};
  mutable std::mutex mu_;  // decoders_, brake_id_, container_
  std::vector<std::string> decoders_;
  FrameSize container_;
  std::optional<ContainerFit> fit_;  // the converter's streaming thread only
  gulong brake_id_ = 0;
  bool removed_ = false;
};

}  // namespace op::video_engine
