// nvinfer custom box parser for OP's end-to-end detectors: YOLO26 (one-to-one head, no NMS) and
// SCRFD with its decode and NMS inside the graph. Both end in one float tensor
// [batch, 300, 6] of rows [x1, y1, x2, y2, score, class_index] in network-input pixels, sorted by
// score and zero-padded, so one parser reads both. nvinfer strips the batch axis before the call,
// so one call sees one frame. The configs use cluster-mode=4 (no clustering): the graph already
// kept one box per object. A tensor of any other shape is refused rather than mis-read.
//
// The entry point's signature is nvinfer's NvDsInferParseCustomFunc
// (sources/includes/nvdsinfer_custom_impl.h; nvinfer page, "custom-lib-path" and
// "parse-bbox-func-name":
// https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvinfer.html).
#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "nvdsinfer_custom_impl.h"

namespace {

constexpr unsigned kFields = 6;

// Rows of the [rows, 6] (or [1, rows, 6]) float tensor, 0 when the layer is not one.
unsigned end2end_rows(const NvDsInferLayerInfo& layer) {
  if (layer.dataType != FLOAT || layer.buffer == nullptr) {
    return 0;
  }
  const NvDsInferDims& d = layer.inferDims;
  if (d.numDims == 2 && d.d[1] == static_cast<int>(kFields)) {
    return static_cast<unsigned>(d.d[0]);
  }
  if (d.numDims == 3 && d.d[0] == 1 && d.d[2] == static_cast<int>(kFields)) {
    return static_cast<unsigned>(d.d[1]);
  }
  return 0;
}

}  // namespace

extern "C" bool NvDsInferParseOpEnd2End(std::vector<NvDsInferLayerInfo> const& layers,
                                        NvDsInferNetworkInfo const& net,
                                        NvDsInferParseDetectionParams const& params,
                                        std::vector<NvDsInferObjectDetectionInfo>& out);

extern "C" bool NvDsInferParseOpEnd2End(std::vector<NvDsInferLayerInfo> const& layers,
                                        NvDsInferNetworkInfo const& net,
                                        NvDsInferParseDetectionParams const& params,
                                        std::vector<NvDsInferObjectDetectionInfo>& out) {
  const NvDsInferLayerInfo* layer = nullptr;
  unsigned rows = 0;
  for (const auto& candidate : layers) {
    rows = end2end_rows(candidate);
    if (rows > 0) {
      layer = &candidate;
      break;
    }
  }
  if (layer == nullptr) {
    return false;
  }

  const auto* data = static_cast<const float*>(layer->buffer);
  const unsigned classes = params.numClassesConfigured;
  const auto width = static_cast<float>(net.width);
  const auto height = static_cast<float>(net.height);
  for (unsigned i = 0; i < rows; ++i) {
    const float* row = data + static_cast<std::size_t>(i) * kFields;
    const float score = row[4];
    if (score <= 0.0F) {
      break;  // sorted by score: the rest is padding
    }
    const float cls = row[5];
    if (cls < 0.0F || static_cast<unsigned>(cls) >= classes) {
      continue;
    }
    const auto class_id = static_cast<unsigned>(cls);
    const float threshold = class_id < params.perClassPreclusterThreshold.size()
                                ? params.perClassPreclusterThreshold[class_id]
                                : 0.0F;
    if (score < threshold) {
      continue;
    }
    const float x1 = std::clamp(row[0], 0.0F, width);
    const float y1 = std::clamp(row[1], 0.0F, height);
    const float x2 = std::clamp(row[2], 0.0F, width);
    const float y2 = std::clamp(row[3], 0.0F, height);
    if (x2 <= x1 || y2 <= y1) {
      continue;
    }
    NvDsInferObjectDetectionInfo box{};
    box.classId = class_id;
    box.left = x1;
    box.top = y1;
    box.width = x2 - x1;
    box.height = y2 - y1;
    box.detectionConfidence = score;
    out.push_back(box);
  }
  return true;
}

// The check CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE makes, as a compile-time assertion (the macro's
// self-calling helper trips -Winfinite-recursion).
static_assert(std::is_same_v<decltype(&NvDsInferParseOpEnd2End), NvDsInferParseCustomFunc>);
