#include "core/box_math.hpp"

#include <algorithm>

namespace op::video_engine {

namespace {

int quarter_turns(int rotation_deg) {
  const int r = ((rotation_deg % 360) + 360) % 360;
  return r % 90 == 0 ? r / 90 : 0;
}

float unit(float v) { return std::clamp(v, 0.0F, 1.0F); }

}  // namespace

int flip_method_for_rotation(int rotation_deg) {
  switch (quarter_turns(rotation_deg)) {
    case 1:
      return 3;
    case 2:
      return 2;
    case 3:
      return 1;
    default:
      return 0;
  }
}

FrameSize displayed_size(FrameSize coded, int rotation_deg) {
  if (quarter_turns(rotation_deg) % 2 == 1) {
    return FrameSize{coded.height, coded.width};
  }
  return coded;
}

std::optional<ContainerFit> fit_to_container(FrameSize decoded, FrameSize container,
                                             int rotation_deg) {
  const auto grid = [](std::uint32_t v) { return (v + 15U) & ~15U; };
  if (container.width == 0 || container.height == 0 || container.width > decoded.width ||
      container.height > decoded.height || grid(container.width) != grid(decoded.width) ||
      grid(container.height) != grid(decoded.height) ||
      (container.width == decoded.width && container.height == decoded.height)) {
    return std::nullopt;
  }
  return ContainerFit{container, displayed_size(container, rotation_deg)};
}

v1::Box normalise_box(float left, float top, float width, float height, FrameSize frame) {
  v1::Box box;
  if (frame.width == 0 || frame.height == 0) {
    return box;
  }
  const auto w = static_cast<float>(frame.width);
  const auto h = static_cast<float>(frame.height);
  box.set_x1(unit(left / w));
  box.set_y1(unit(top / h));
  box.set_x2(unit((left + width) / w));
  box.set_y2(unit((top + height) / h));
  return box;
}

}  // namespace op::video_engine
