// The closed refusal codes, from what a slot's source told us (run RV5's codec matrix,
// docs/research/video_engine.md, "Codecs and refusals"). A refusal is decided before a frame of
// the video is batched, so a refused video costs no inference and no host copy.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "core/events.hpp"

namespace op::video_engine {

// The NVDEC decoder; every other decoder (theoradec, avdec_*) decodes into host memory.
inline constexpr const char* kNvdecDecoder = "nvv4l2decoder";

// What a slot's source bin reported, already sorted by the pipeline from the GStreamer error.
enum class SourceFault : std::uint8_t {
  kMissingPlugin,     // no decoder for the stream (ProRes): core error missing-plugin
  kNoPlayableStream,  // the demuxer exposed no stream (a missing moov, or a video track qtdemux
                      // dropped as a "preview" beside a long chapter track)
  kDemux,             // the container is damaged (truncated moov)
  kNotAVideo,         // typefinding found another kind of file
  kDecode,            // the decoder failed on the bitstream
  kOther,
};

// `request_has_video`: the request carries a duration and a frame rate, so registration read a
// video track from this file. A file like that which shows no stream here is curable by the
// prepared copy (video_codec); without it the file is unreadable (final).
v1::Refusal refusal_for_fault(SourceFault fault, bool request_has_video, const std::string& detail);

// A slot whose decoder is not NVDEC is refused before its first frame is batched.
std::optional<v1::Refusal> refusal_for_decoder(const std::string& decoder);

// The source ended without any video frame and without an error.
v1::Refusal refusal_for_no_video(bool request_has_video);

}  // namespace op::video_engine
