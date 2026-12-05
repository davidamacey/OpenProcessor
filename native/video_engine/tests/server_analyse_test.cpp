// Analyse, Cancel and the drain, over a real loopback gRPC server and a fake pipeline.
#include <gtest/gtest.h>

#include "server_fixture.hpp"

namespace {

using namespace op::video_engine;
using namespace op::video_engine::testing;

TEST(Analyse, StreamsTheEventsInOrderAndAcknowledgesEachWindow) {
  ServerFixture fixture;
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  EXPECT_EQ(fixture.pipeline.job("v1").path(), "/data/store/originals/v1.mp4");
  EventSink& sink = fixture.pipeline.sink("v1");
  sink.on_still(still_at(0.0));
  sink.on_still(still_at(2.0));
  sink.on_window_end(window(1, 0.0, 60.0, false));
  ASSERT_TRUE(fixture.pipeline.wait_delivered("v1", 1, 5s));
  sink.on_still(still_at(62.0));
  sink.on_window_end(window(2, 60.0, 120.0, true));
  ASSERT_TRUE(call.ended_within(5s));
  EXPECT_TRUE(call.status().ok()) << call.status().error_message();
  const auto events = call.events();
  ASSERT_EQ(events.size(), 5U);
  EXPECT_TRUE(events[0].has_still());
  EXPECT_DOUBLE_EQ(events[1].still().t_s(), 2.0);
  EXPECT_TRUE(events[2].has_window_end());
  EXPECT_EQ(events[2].window_end().window_no(), 1U);
  EXPECT_TRUE(events[4].window_end().done());
  EXPECT_EQ(fixture.status().slots_free(), 4U) << "the slot was not given back";
}

TEST(Analyse, ARefusalEndsTheStreamWithItsCode) {
  ServerFixture fixture;
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  v1::Refusal refusal;
  refusal.set_code(v1::VIDEO_CODEC);
  refusal.set_detail("decoder theoradec");
  fixture.pipeline.sink("v1").on_refusal(refusal);
  ASSERT_TRUE(call.ended_within(5s));
  EXPECT_TRUE(call.status().ok());
  const auto events = call.events();
  ASSERT_EQ(events.size(), 1U);
  EXPECT_EQ(events[0].refusal().code(), v1::VIDEO_CODEC);
}

constexpr std::size_t kEightMiB = std::size_t{8} * 1024 * 1024;

TEST(Analyse, AStillAtTheEightMebibyteCapPasses) {
  ServerFixture fixture;
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  fixture.pipeline.sink("v1").on_still(still_at(0.0, kEightMiB));
  fixture.pipeline.sink("v1").on_window_end(window(1, 0.0, 5.0, true));
  ASSERT_TRUE(call.ended_within(5s));
  EXPECT_TRUE(call.status().ok()) << call.status().error_message();
  ASSERT_EQ(call.events().size(), 2U);
  EXPECT_EQ(call.events()[0].still().jpeg().size(), kEightMiB);
}

struct Invalid {
  const char* what;
  void (*edit)(v1::AnalyseRequest&);
};

TEST(Analyse, AnInvalidRequestNeverReachesThePipeline) {
  const Invalid cases[] = {
      {"empty video_ref", [](v1::AnalyseRequest& r) { r.clear_video_ref(); }},
      {"relative path", [](v1::AnalyseRequest& r) { r.set_path("data/store/a.mp4"); }},
      {"dot dot", [](v1::AnalyseRequest& r) { r.set_path("/data/store/../etc/passwd"); }},
      {"double slash", [](v1::AnalyseRequest& r) { r.set_path("/data/store//a.mp4"); }},
      {"outside the mounts", [](v1::AnalyseRequest& r) { r.set_path("/etc/passwd"); }},
      {"prefix only", [](v1::AnalyseRequest& r) { r.set_path("/data/storefront/a.mp4"); }},
      {"the mount itself", [](v1::AnalyseRequest& r) { r.set_path("/data/store"); }},
      {"rotation", [](v1::AnalyseRequest& r) { r.set_rotation_deg(45); }},
      {"sample step", [](v1::AnalyseRequest& r) { r.set_sample_every_s(0.0); }},
      {"negative start", [](v1::AnalyseRequest& r) { r.set_start_s(-1.0); }},
  };
  ServerFixture fixture;
  for (const Invalid& item : cases) {
    v1::AnalyseRequest request = valid_request("v1");
    item.edit(request);
    StreamCall call(*fixture.stub, request);
    ASSERT_TRUE(call.ended_within(5s)) << item.what;
    EXPECT_EQ(call.status().error_code(), ::grpc::StatusCode::INVALID_ARGUMENT) << item.what;
  }
  EXPECT_TRUE(fixture.pipeline.submitted().empty());
}

TEST(Analyse, AValidRequestUnderTheSecondMountPasses) {
  ServerFixture fixture;
  v1::AnalyseRequest request = valid_request("v1");
  request.set_path("/data/source/holiday/clip.mov");
  request.set_rotation_deg(90);
  StreamCall call(*fixture.stub, request);
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
}

TEST(Analyse, AnEngineWithAMissingEngineRefusesAndNamesIt) {
  ServerFixture fixture;
  EngineFacts facts = ready_facts();
  facts.models[1].engine_built = false;
  fixture.pipeline.set_facts(facts);
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(call.ended_within(5s));
  EXPECT_EQ(call.status().error_code(), ::grpc::StatusCode::UNAVAILABLE);
  EXPECT_NE(call.status().error_message().find("faces"), std::string::npos);
  EXPECT_TRUE(fixture.pipeline.submitted().empty());
}

TEST(Analyse, APipelineThatRefusesTheJobGivesTheSlotBack) {
  ServerFixture fixture;
  fixture.pipeline.submit_result = SubmitResult::kNotReady;
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(call.ended_within(5s));
  EXPECT_EQ(call.status().error_code(), ::grpc::StatusCode::UNAVAILABLE);
  EXPECT_EQ(fixture.status().slots_free(), 4U);
}

TEST(Analyse, ASlotThatFreesShortlyAfterTheLastEventIsOfferedAgain) {
  ServerFixture fixture;
  fixture.pipeline.no_free_slot_answers = 3;
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s))
      << "the job was dropped at the first kNoFreeSlot";
  EXPECT_EQ(fixture.pipeline.submitted().size(), 4U);
}

TEST(Analyse, APipelineWithNoSlotForGoodAnswersUnavailableAndFreesTheAdmission) {
  ServerFixture fixture;
  fixture.pipeline.no_free_slot_answers = 1000;
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(call.ended_within(5s));
  EXPECT_EQ(call.status().error_code(), ::grpc::StatusCode::UNAVAILABLE);
  EXPECT_EQ(fixture.status().slots_free(), 4U);
}

TEST(Analyse, TheSameVideoTwiceIsRefused) {
  ServerFixture fixture;
  StreamCall first(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  StreamCall second(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(second.ended_within(5s));
  EXPECT_EQ(second.status().error_code(), ::grpc::StatusCode::ALREADY_EXISTS);
}

TEST(Analyse, WaitingBeyondTheSlotCountAnswersResourceExhausted) {
  ServerFixture fixture(1, 0);
  StreamCall running(*fixture.stub, valid_request("run"));
  ASSERT_TRUE(fixture.pipeline.wait_started("run", 5s));
  StreamCall waiting(*fixture.stub, valid_request("wait"));
  ASSERT_TRUE(fixture.wait_waiting(1));
  StreamCall refused(*fixture.stub, valid_request("one-too-many"));
  ASSERT_TRUE(refused.ended_within(5s));
  EXPECT_EQ(refused.status().error_code(), ::grpc::StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(fixture.status().waiting(), 1U);
}

TEST(Analyse, AWaitingVideoStartsWhenASlotIsFree) {
  ServerFixture fixture(1, 0);
  StreamCall running(*fixture.stub, valid_request("run"));
  ASSERT_TRUE(fixture.pipeline.wait_started("run", 5s));
  StreamCall waiting(*fixture.stub, valid_request("wait"));
  ASSERT_TRUE(fixture.wait_waiting(1));
  EXPECT_FALSE(fixture.pipeline.wait_started("wait", 200ms));
  fixture.pipeline.sink("run").on_window_end(window(1, 0.0, 5.0, true));
  ASSERT_TRUE(running.ended_within(5s));
  ASSERT_TRUE(fixture.pipeline.wait_started("wait", 5s));
}

TEST(Cancel, EndsARunningVideoAndFreesItsSlot) {
  ServerFixture fixture(1, 0);
  StreamCall running(*fixture.stub, valid_request("run"));
  ASSERT_TRUE(fixture.pipeline.wait_started("run", 5s));
  StreamCall waiting(*fixture.stub, valid_request("wait"));
  ASSERT_TRUE(fixture.wait_waiting(1));
  ::grpc::ClientContext context;
  v1::CancelRequest request;
  request.set_video_ref("run");
  v1::CancelReply reply;
  EXPECT_TRUE(fixture.stub->Cancel(&context, request, &reply).ok());
  ASSERT_TRUE(running.ended_within(5s));
  EXPECT_EQ(running.status().error_code(), ::grpc::StatusCode::CANCELLED);
  EXPECT_TRUE(fixture.pipeline.wait_cancelled("run", 5s));
  ASSERT_TRUE(fixture.pipeline.wait_started("wait", 5s)) << "the freed slot was not reused";
}

TEST(Cancel, EndsAWaitingVideo) {
  ServerFixture fixture(1, 0);
  StreamCall running(*fixture.stub, valid_request("run"));
  ASSERT_TRUE(fixture.pipeline.wait_started("run", 5s));
  StreamCall waiting(*fixture.stub, valid_request("wait"));
  ASSERT_TRUE(fixture.wait_waiting(1));
  ::grpc::ClientContext context;
  v1::CancelRequest request;
  request.set_video_ref("wait");
  v1::CancelReply reply;
  EXPECT_TRUE(fixture.stub->Cancel(&context, request, &reply).ok());
  ASSERT_TRUE(waiting.ended_within(5s));
  EXPECT_EQ(waiting.status().error_code(), ::grpc::StatusCode::CANCELLED);
  EXPECT_FALSE(fixture.pipeline.wait_started("wait", 100ms));
}

TEST(Cancel, AnUnknownVideoIsNotFound) {
  ServerFixture fixture;
  ::grpc::ClientContext context;
  v1::CancelRequest request;
  request.set_video_ref("nobody");
  v1::CancelReply reply;
  EXPECT_EQ(fixture.stub->Cancel(&context, request, &reply).error_code(),
            ::grpc::StatusCode::NOT_FOUND);
}

TEST(Analyse, AClientThatGoesAwayStopsTheVideo) {
  ServerFixture fixture;
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  call.cancel();
  EXPECT_TRUE(fixture.pipeline.wait_cancelled("v1", 5s));
  EXPECT_TRUE(fixture.wait_waiting(0));
  EXPECT_TRUE(fixture.wait_slots_free(4));
}

TEST(IdleRelease, ACallWithNoProgressIsCancelledAndItsSlotFreed) {
  ServerFixture fixture(4, 0, 300ms);
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  EXPECT_EQ(fixture.status().slots_free(), 3U);
  EXPECT_TRUE(fixture.pipeline.wait_cancelled("v1", 5s));
  EXPECT_TRUE(call.ended_within(5s));
  EXPECT_TRUE(fixture.wait_slots_free(4));
  EXPECT_EQ(fixture.server->service().counts().idle_releases_total, 1U);
  EXPECT_EQ(fixture.server->service().counts().slots_held, 0U);
}

TEST(IdleRelease, AClientThatKeepsReadingKeepsItsSlot) {
  ServerFixture fixture(4, 0, 1s);
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  for (std::uint32_t no = 0; no < 6; ++no) {
    std::this_thread::sleep_for(250ms);
    fixture.pipeline.sink("v1").on_window_end(window(no, no * 2.0, no * 2.0 + 2.0, false));
  }
  EXPECT_EQ(fixture.status().slots_free(), 3U);
  EXPECT_TRUE(fixture.pipeline.cancelled().empty());
  EXPECT_EQ(fixture.server->service().counts().idle_releases_total, 0U);
  fixture.pipeline.sink("v1").on_window_end(window(6, 12.0, 14.0, true));
  EXPECT_TRUE(call.ended_within(5s));
  EXPECT_TRUE(call.status().ok());
}

// The client stays connected and never reads: the server's Write blocks on flow control, where no
// IsCancelled poll reaches it, until the idle watch cancels the call.
TEST(IdleRelease, AClientThatNeverReadsDoesNotHoldASlotForever) {
  ServerFixture fixture(4, 0, 1s);
  ::grpc::ClientContext context;
  const auto reader = fixture.stub->Analyse(&context, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  for (int i = 0; i < 48; ++i) {
    fixture.pipeline.sink("v1").on_still(still_at(i, 1024 * 1024));
  }
  EXPECT_TRUE(fixture.pipeline.wait_cancelled("v1", 15s));
  EXPECT_TRUE(fixture.wait_slots_free(4));
  EXPECT_EQ(fixture.server->service().counts().idle_releases_total, 1U);
  context.TryCancel();
  EXPECT_FALSE(reader->Finish().ok());
}

// A job that restarts a video cancels its stale call first. The stale call is blocked writing to a
// client that does not read, where only a cancelled context reaches it (the idle timeout is the
// default, ten minutes): Cancel must end it at once so the retry is admitted.
TEST(Cancel, EndsACallBlockedWritingToAClientThatDoesNotRead) {
  ServerFixture fixture(4, 0);
  ::grpc::ClientContext context;
  const auto reader = fixture.stub->Analyse(&context, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  for (int i = 0; i < 48; ++i) {
    fixture.pipeline.sink("v1").on_still(still_at(i, 1024 * 1024));
  }
  std::this_thread::sleep_for(500ms);
  ::grpc::ClientContext cancel_context;
  v1::CancelRequest request;
  request.set_video_ref("v1");
  v1::CancelReply reply;
  EXPECT_TRUE(fixture.stub->Cancel(&cancel_context, request, &reply).ok());
  EXPECT_TRUE(fixture.pipeline.wait_cancelled("v1", 5s));
  EXPECT_TRUE(fixture.wait_slots_free(4));
  EXPECT_EQ(fixture.server->service().counts().idle_releases_total, 0U);
  context.TryCancel();
  EXPECT_FALSE(reader->Finish().ok());
}

TEST(Analyse, ARetryOfAVideoAlreadyInTheEngineIsRefusedAlreadyExistsUntilItsCallEnds) {
  ServerFixture fixture;
  StreamCall first(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  StreamCall retry(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(retry.ended_within(5s));
  EXPECT_EQ(retry.status().error_code(), ::grpc::StatusCode::ALREADY_EXISTS);
  ::grpc::ClientContext context;
  v1::CancelRequest request;
  request.set_video_ref("v1");
  v1::CancelReply reply;
  EXPECT_TRUE(fixture.stub->Cancel(&context, request, &reply).ok());
  ASSERT_TRUE(first.ended_within(5s));
  ASSERT_TRUE(fixture.wait_slots_free(4));
  StreamCall again(*fixture.stub, valid_request("v1"));
  EXPECT_TRUE(fixture.pipeline.wait_started("v1", 5s)) << "the video was not admitted after Cancel";
}

TEST(Drain, EndsARunningVideoAtItsNextWindowEnd) {
  ServerFixture fixture;
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  std::future<bool> drained =
      std::async(std::launch::async, [&] { return fixture.server->drain_and_stop(20s); });
  EXPECT_FALSE(call.ended_within(300ms)) << "the video was cut before its window ended";
  fixture.pipeline.sink("v1").on_still(still_at(1.0));
  fixture.pipeline.sink("v1").on_window_end(window(1, 0.0, 42.5, false));
  ASSERT_TRUE(call.ended_within(5s));
  EXPECT_EQ(call.status().error_code(), ::grpc::StatusCode::UNAVAILABLE);
  EXPECT_NE(call.status().error_message().find("resume at 42.5"), std::string::npos)
      << call.status().error_message();
  EXPECT_EQ(call.events().size(), 2U) << "the closed window must reach the client";
  EXPECT_TRUE(fixture.pipeline.wait_cancelled("v1", 5s));
  ASSERT_EQ(drained.wait_for(10s), std::future_status::ready);
  EXPECT_TRUE(drained.get());
}

TEST(Drain, EndsTheRestAfterTheGrace) {
  ServerFixture fixture;
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(fixture.pipeline.wait_started("v1", 5s));
  const bool clean = fixture.server->drain_and_stop(300ms);
  EXPECT_FALSE(clean);
  ASSERT_TRUE(call.ended_within(5s));
  EXPECT_EQ(call.status().error_code(), ::grpc::StatusCode::UNAVAILABLE);
  EXPECT_TRUE(fixture.pipeline.wait_cancelled("v1", 5s));
}

TEST(Drain, RefusesNewVideosAndReportsNotReady) {
  ServerFixture fixture;
  fixture.server->begin_drain();
  EXPECT_TRUE(fixture.server->service().draining());
  EXPECT_FALSE(fixture.status().ready());
  StreamCall call(*fixture.stub, valid_request("v1"));
  ASSERT_TRUE(call.ended_within(5s));
  EXPECT_EQ(call.status().error_code(), ::grpc::StatusCode::UNAVAILABLE);
  EXPECT_TRUE(fixture.pipeline.submitted().empty());
}

}  // namespace
