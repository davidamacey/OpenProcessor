// The end-to-end parser on hand-made tensors: rows, padding, classes, thresholds, shapes.
#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include "nvdsinfer_custom_impl.h"

extern "C" bool NvDsInferParseOpEnd2End(std::vector<NvDsInferLayerInfo> const& layers,
                                        NvDsInferNetworkInfo const& net,
                                        NvDsInferParseDetectionParams const& params,
                                        std::vector<NvDsInferObjectDetectionInfo>& out);

namespace {

struct Tensor {
  std::vector<float> data;
  NvDsInferLayerInfo layer{};

  explicit Tensor(std::vector<float> rows, int dims = 2) : data(std::move(rows)) {
    layer.dataType = FLOAT;
    layer.buffer = data.data();
    layer.layerName = "output0";
    const int n = static_cast<int>(data.size() / 6);
    if (dims == 2) {
      layer.inferDims.numDims = 2;
      layer.inferDims.d[0] = n;
      layer.inferDims.d[1] = 6;
    } else {
      layer.inferDims.numDims = 3;
      layer.inferDims.d[0] = 1;
      layer.inferDims.d[1] = n;
      layer.inferDims.d[2] = 6;
    }
  }
};

NvDsInferNetworkInfo net640() {
  NvDsInferNetworkInfo net{};
  net.width = 640;
  net.height = 640;
  net.channels = 3;
  return net;
}

NvDsInferParseDetectionParams params(unsigned classes, float threshold) {
  NvDsInferParseDetectionParams p{};
  p.numClassesConfigured = classes;
  p.perClassPreclusterThreshold.assign(classes, threshold);
  return p;
}

std::vector<NvDsInferObjectDetectionInfo> parse(const Tensor& t,
                                                const NvDsInferParseDetectionParams& p,
                                                bool* ok = nullptr) {
  std::vector<NvDsInferObjectDetectionInfo> out;
  const bool r = NvDsInferParseOpEnd2End({t.layer}, net640(), p, out);
  if (ok != nullptr) {
    *ok = r;
  }
  return out;
}

TEST(End2EndParser, ReadsRowsUntilThePadding) {
  const Tensor t({10, 20, 110, 220, 0.9F, 0,  //
                  0,  0,  50,  50,  0.6F, 2,  //
                  0,  0,  0,   0,   0,    0,  //
                  5,  5,  60,  60,  0.8F, 1});
  bool ok = false;
  const auto boxes = parse(t, params(80, 0.25F), &ok);
  ASSERT_TRUE(ok);
  ASSERT_EQ(boxes.size(), 2U);
  EXPECT_EQ(boxes[0].classId, 0U);
  EXPECT_FLOAT_EQ(boxes[0].left, 10);
  EXPECT_FLOAT_EQ(boxes[0].top, 20);
  EXPECT_FLOAT_EQ(boxes[0].width, 100);
  EXPECT_FLOAT_EQ(boxes[0].height, 200);
  EXPECT_FLOAT_EQ(boxes[0].detectionConfidence, 0.9F);
  EXPECT_EQ(boxes[1].classId, 2U);
}

TEST(End2EndParser, SkipsUnknownClassesLowScoresAndEmptyBoxes) {
  const Tensor t({0,  0,  10, 10, 0.9F, 80,  // class index past the labels
                  0,  0,  10, 10, 0.2F, 1,   // under the class threshold
                  30, 30, 30, 40, 0.9F, 1,   // zero width
                  0,  0,  10, 10, 0.5F, 1});
  const auto boxes = parse(t, params(80, 0.25F));
  ASSERT_EQ(boxes.size(), 1U);
  EXPECT_FLOAT_EQ(boxes[0].detectionConfidence, 0.5F);
}

TEST(End2EndParser, ClampsToTheNetworkInput) {
  const Tensor t({-5, -5, 700, 700, 0.9F, 0}, 3);
  const auto boxes = parse(t, params(1, 0.25F));
  ASSERT_EQ(boxes.size(), 1U);
  EXPECT_FLOAT_EQ(boxes[0].left, 0);
  EXPECT_FLOAT_EQ(boxes[0].top, 0);
  EXPECT_FLOAT_EQ(boxes[0].width, 640);
  EXPECT_FLOAT_EQ(boxes[0].height, 640);
}

TEST(End2EndParser, RefusesATensorOfAnotherShape) {
  // A raw (4 + classes) x anchors head is not an end-to-end tensor.
  Tensor t(std::vector<float>(std::size_t{84} * 10, 0.5F));
  t.layer.inferDims.numDims = 2;
  t.layer.inferDims.d[0] = 84;
  t.layer.inferDims.d[1] = 10;
  bool ok = true;
  const auto boxes = parse(t, params(80, 0.25F), &ok);
  EXPECT_FALSE(ok);
  EXPECT_TRUE(boxes.empty());
}

}  // namespace
