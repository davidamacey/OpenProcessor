// Rotation, the container crop and box normalisation. Each slot's nvvideoconvert cuts the decoded
// frame to the container's size (src-crop, fit_to_container) and turns it upright (flip-method from
// the display matrix) before the mux, and the mux does not scale, so every box the detectors and
// the tracker give, and every still, is in pixels of the displayed frame.
#pragma once

#include <cstdint>
#include <optional>

#include "core/events.hpp"

namespace op::video_engine {

struct FrameSize {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

// nvvideoconvert's flip-method for a clockwise display rotation: 0 none, 1 counter-clockwise 90,
// 2 rotate 180, 3 clockwise 90 (gst-inspect of nvvideoconvert, "flip-method"). Rotations other
// than multiples of 90 are treated as 0.
int flip_method_for_rotation(int rotation_deg);

// The displayed size of a coded frame after the rotation.
FrameSize displayed_size(FrameSize coded, int rotation_deg);

// The part of a decoded frame a slot shows, and its size once turned (the slot's output caps).
struct ContainerFit {
  FrameSize crop;   // from the top-left corner, in decoded pixels (nvvideoconvert src-crop)
  FrameSize shown;  // the crop after the rotation
};

// A decoder emits the coded picture less the codec's own crop (H.264 frame cropping, the HEVC
// conformance window). Some encoders leave that crop out and write the shown size only in the
// container: set V's GoPro clips code 864x480 and their MP4 sample entry says 854x480. FFmpeg's
// H.264 decoder then shows the container's size when it is not larger and lies on the same 16-pixel
// grid, cutting the right and bottom (libavcodec/h264_slice.c, init_dimensions, "handle container
// cropping"); this is that rule, so a still matches the playback copy and the gate's reference,
// both FFmpeg's. Empty when the container adds nothing or names another size.
std::optional<ContainerFit> fit_to_container(FrameSize decoded, FrameSize container,
                                             int rotation_deg);

// A box in displayed-frame pixels (left, top, width, height) as x1 y1 x2 y2 in 0..1.
v1::Box normalise_box(float left, float top, float width, float height, FrameSize frame);

}  // namespace op::video_engine
