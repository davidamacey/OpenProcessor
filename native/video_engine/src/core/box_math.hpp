// Rotation and box normalisation. Each slot's nvvideoconvert turns the decoded frame upright
// (flip-method from the display matrix) before the mux, and the mux does not scale, so every box
// the detectors and the tracker give is in pixels of the displayed frame.
#pragma once

#include <cstdint>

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

// A box in displayed-frame pixels (left, top, width, height) as x1 y1 x2 y2 in 0..1.
v1::Box normalise_box(float left, float top, float width, float height, FrameSize frame);

}  // namespace op::video_engine
