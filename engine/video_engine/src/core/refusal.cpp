#include "core/refusal.hpp"

#include <utility>

namespace op::video_engine {

namespace {

v1::Refusal make(v1::RefusalCode code, std::string detail) {
  v1::Refusal r;
  r.set_code(code);
  r.set_detail(std::move(detail));
  return r;
}

}  // namespace

v1::Refusal refusal_for_fault(SourceFault fault, bool request_has_video,
                              const std::string& detail) {
  switch (fault) {
    case SourceFault::kMissingPlugin:
      return make(v1::VIDEO_CODEC, detail);
    case SourceFault::kNoPlayableStream:
      return make(request_has_video ? v1::VIDEO_CODEC : v1::VIDEO_UNREADABLE, detail);
    case SourceFault::kDecode:
      return make(v1::VIDEO_CORRUPT, detail);
    case SourceFault::kDemux:
    case SourceFault::kNotAVideo:
    case SourceFault::kOther:
      break;
  }
  return make(v1::VIDEO_UNREADABLE, detail);
}

std::optional<v1::Refusal> refusal_for_decoder(const std::string& decoder) {
  if (decoder == kNvdecDecoder) {
    return std::nullopt;
  }
  return make(v1::VIDEO_CODEC,
              "decoder " + (decoder.empty() ? std::string("none") : decoder) + " is not NVDEC");
}

v1::Refusal refusal_for_no_video(bool request_has_video) {
  return make(request_has_video ? v1::VIDEO_CODEC : v1::VIDEO_UNREADABLE,
              "the file gave no video stream");
}

}  // namespace op::video_engine
