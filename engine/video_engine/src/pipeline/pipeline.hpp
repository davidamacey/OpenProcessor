// The DeepStream implementation of VideoPipeline: one long-lived chain per GPU.
//
//   slot bins x K -> nvstreammux (new, adaptive batching, no scaling)
//     -> queue -> nvinfer objects [-> nvinfer faces, path F] -> queue -> nvtracker
//     [-> queue -> nvinfer faces on person, path P] -> queue -> fakesink [the sink probe]
//
// Service Maker C++ builds and runs the fixed chain (Pipeline::add, link, start;
// https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_service_maker_cpp.html); the
// slots are GStreamer C API bins on its GstBin (pipeline/slots.hpp). Threads: gRPC handlers call
// submit, cancel and window_delivered; the sink probe runs on the chain's streaming thread; slot
// bins are added and removed on the GLib main loop Service Maker runs. One mutex guards the slot
// table; sinks are called with it held, so a sink must queue and return. The main loop never calls
// into a slot bin (start, remove, seek) with it held: stopping a bin waits for a streaming thread
// that may be waiting for this mutex, and starting one posts bus messages whose handler takes it.
#pragma once

#include <gst/gst.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/tracker_capture.hpp"
#include "core/window_builder.hpp"
#include "pipeline/config_check.hpp"
#include "pipeline/engine.hpp"
#include "pipeline/probes.hpp"
#include "pipeline/slots.hpp"

namespace deepstream {
class Pipeline;
}

namespace op::video_engine {

// Where the face detector sits (run RV6 decides): none, P (a secondary detector on the person
// boxes, after the tracker; a face carries its person's track) or F (a second primary detector
// before the tracker; a face is tracked itself).
enum class FacePath : std::uint8_t { kNone, kSecondary, kPrimary };

struct PipelineOptions {
  int gpu_id = 0;
  std::uint32_t slots = 16;
  std::uint32_t batch = 0;  // 0: one frame per slot
  std::string mux_config;
  std::string objects_config;
  std::string faces_config;
  // The manifest's names and precisions of the rendered configs (render_engine_configs), for
  // Status; without them a model is named by its ONNX file and network-mode.
  std::vector<RenderedModel> models;
  FacePath face_path = FacePath::kNone;
  std::string tracker_config;
  std::string tracker_lib = "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so";
  // The object encoder's only quality knob (NvDsObjEncUsrArgs::quality, 1 to 100; its libjpeg
  // encode is 4:2:0 at any quality). 95 is the top of libjpeg's recommended range: above it the
  // file grows sharply for a gain SSIM measures but the eye rarely sees (libjpeg-turbo usage.txt).
  int jpeg_quality = 95;
  // Called with every frame of a running video, as the core sees it (the CLI's --record-meta).
  std::function<void(const FrameRecord&)> record_frame;
  // Called with every frame of a running video and what the tracker capture adds to it (the CLI's
  // --capture-tracker). The tracker config must switch on `outputTerminatedTracks` and
  // `outputShadowTracks` (check_tracker_capture_outputs); create refuses it when it does not.
  std::function<void(const FrameRecord&, const CaptureExtras&)> record_capture;
};

class DeepStreamPipeline final : public VideoPipeline, private BatchListener, private SlotListener {
 public:
  // Reads and checks every config; null with `defects` filled (each naming its file) when one
  // is defective. Starts nothing.
  static std::unique_ptr<DeepStreamPipeline> create(PipelineOptions options,
                                                    std::vector<std::string>* defects);

  DeepStreamPipeline(const DeepStreamPipeline&) = delete;
  DeepStreamPipeline& operator=(const DeepStreamPipeline&) = delete;
  DeepStreamPipeline(DeepStreamPipeline&&) = delete;
  DeepStreamPipeline& operator=(DeepStreamPipeline&&) = delete;
  ~DeepStreamPipeline() override;

  // Builds the chain and plays it; false (with `error`) when Service Maker refuses.
  bool start(std::string* error);
  void stop();

  SubmitResult submit(SlotJob job, EventSink& sink) override;
  bool cancel(const std::string& video_ref) override;
  void window_delivered(const std::string& video_ref) override;
  [[nodiscard]] PipelineStats stats() const override;
  BuildReport build_engines() override;
  [[nodiscard]] EngineFacts facts() const override;

 private:
  struct Slot;
  class SlotSink;

  explicit DeepStreamPipeline(PipelineOptions options);

  // BatchListener (streaming thread)
  void on_batch(GstBuffer* buffer) override;
  void on_stream_eos(std::uint32_t slot) override;
  void on_pad_deleted(std::uint32_t slot) override;
  // SlotListener (streaming threads)
  void on_decoder_refused(std::uint32_t slot, std::uint64_t generation,
                          const std::string& decoders) override;
  void on_seek_due(std::uint32_t slot, std::uint64_t generation) override;

  static GstBusSyncReply bus_sync(GstBus* bus, GstMessage* message, gpointer self);
  GstBusSyncReply on_bus(GstMessage* message);

  // Main-loop work, keyed by slot and generation so a late call finds a recycled slot unchanged.
  enum class LoopTask : std::uint8_t { kStart, kSeek, kRemove, kForceFree };
  void schedule(LoopTask task, std::uint32_t slot, std::uint64_t generation, unsigned delay_s = 0);
  void run(LoopTask task, std::uint32_t slot, std::uint64_t generation);

  // With mu_ held.
  Slot* live_slot(std::uint32_t slot, std::uint64_t generation);
  Slot* slot_of_ref(const std::string& video_ref);
  void end_slot(Slot& s);
  void refuse_slot(Slot& s, v1::Refusal refusal);
  [[nodiscard]] std::vector<NvinferConfig> nvinfer_configs() const;
  [[nodiscard]] ModelFacts label_of(const NvinferConfig& config) const;

  PipelineOptions options_;
  NvinferConfig objects_;
  NvinferConfig faces_;
  Detectors detectors_;
  std::uint32_t shadow_age_ = 0;

  std::unique_ptr<deepstream::Pipeline> pipeline_;
  GstElement* bin_ = nullptr;
  GstElement* mux_ = nullptr;
  std::unique_ptr<StillEncoder> encoder_;
  // The detections seen at the tracker's input, while a capture runs (options_.record_capture).
  std::unique_ptr<InputStore> capture_inputs_;

  mutable std::mutex mu_;
  std::vector<std::unique_ptr<Slot>> slots_;
  std::uint64_t next_generation_ = 1;
  bool running_ = false;
  PipelineStats stats_;
};

}  // namespace op::video_engine
