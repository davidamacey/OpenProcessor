// EngineStatus: slot counts, models, and the reason the engine is not ready.
#include <gtest/gtest.h>

#include "server/status.hpp"
#include "server_fixture.hpp"

namespace {

using namespace op::video_engine;
using namespace op::video_engine::testing;

TEST(Status, ReportsSlotCountsModelsAndTheCard) {
  const AdmissionSnapshot admission{16, 2, 5, 3};
  const v1::EngineStatus status = build_engine_status(ready_facts(), admission, false);
  EXPECT_TRUE(status.ready());
  EXPECT_EQ(status.not_ready_reason(), "");
  EXPECT_EQ(status.slots_total(), 16U);
  EXPECT_EQ(status.slots_free(), 11U);
  EXPECT_EQ(status.fresh_slots(), 2U);
  EXPECT_EQ(status.waiting(), 3U);
  ASSERT_EQ(status.models_size(), 2);
  EXPECT_EQ(status.models(0).name(), "detector");
  EXPECT_EQ(status.models(0).precision(), "fp16");
  EXPECT_TRUE(status.models(0).engine_built());
  EXPECT_EQ(status.gpu_name(), "Test GPU");
  EXPECT_EQ(status.gpu_uuid(), "GPU-test");
  EXPECT_TRUE(status.registry_ok());
}

TEST(Status, AModelWhoseEngineIsMissingIsNotReadyAndNamed) {
  EngineFacts facts = ready_facts();
  facts.models[1].engine_built = false;
  const v1::EngineStatus status = build_engine_status(facts, AdmissionSnapshot{4, 0, 0, 0}, false);
  EXPECT_FALSE(status.ready());
  EXPECT_EQ(status.not_ready_reason(), "engine not built: faces");
  EXPECT_FALSE(status.models(1).engine_built());
  EXPECT_TRUE(status.models(0).engine_built());
}

TEST(Status, EveryMissingEngineIsNamed) {
  EngineFacts facts = ready_facts();
  facts.models[0].engine_built = false;
  facts.models[1].engine_built = false;
  const v1::EngineStatus status = build_engine_status(facts, AdmissionSnapshot{4, 0, 0, 0}, false);
  EXPECT_EQ(status.not_ready_reason(), "engine not built: detector, faces");
}

TEST(Status, AnIncompleteRegistryOrNoModelOrDrainingIsNotReady) {
  EngineFacts facts = ready_facts();
  facts.registry_ok = false;
  EXPECT_FALSE(build_engine_status(facts, AdmissionSnapshot{4, 0, 0, 0}, false).ready());
  EXPECT_FALSE(build_engine_status(EngineFacts{}, AdmissionSnapshot{4, 0, 0, 0}, false).ready());
  const v1::EngineStatus draining =
      build_engine_status(ready_facts(), AdmissionSnapshot{4, 0, 0, 0}, true);
  EXPECT_FALSE(draining.ready());
  EXPECT_NE(draining.not_ready_reason().find("draining"), std::string::npos);
}

TEST(Status, TheServiceAnswersWhatThePipelineReports) {
  ServerFixture fixture(4, 1);
  v1::EngineStatus status = fixture.status();
  EXPECT_TRUE(status.ready());
  EXPECT_EQ(status.slots_total(), 4U);
  EXPECT_EQ(status.fresh_slots(), 1U);
  EngineFacts facts = ready_facts();
  facts.models[0].engine_built = false;
  fixture.pipeline.set_facts(facts);
  status = fixture.status();
  EXPECT_FALSE(status.ready());
  EXPECT_EQ(status.not_ready_reason(), "engine not built: detector");
}

}  // namespace
