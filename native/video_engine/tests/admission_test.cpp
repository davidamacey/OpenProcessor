// Admission: K slots, fresh slots held back, solo requests, a bounded waiting line.
// Every wait is bounded by a future timeout inside the test.
#include "server/admission.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using op::video_engine::Admission;
using op::video_engine::AdmissionRequest;
using op::video_engine::Admit;
using op::video_engine::CancelWhere;
using namespace std::chrono_literals;

namespace v1 = op::video_engine::v1;

const std::function<bool()> kNeverGone = [] { return false; };

AdmissionRequest backlog(const std::string& ref, bool solo = false) {
  return AdmissionRequest{ref, v1::PRIORITY_BACKLOG, solo};
}
AdmissionRequest fresh(const std::string& ref, bool solo = false) {
  return AdmissionRequest{ref, v1::PRIORITY_FRESH, solo};
}

// Runs acquire on its own thread; the result is read with a bound.
struct Waiter {
  std::future<Admit> result;
  std::thread thread;
  Waiter(Admission& admission, AdmissionRequest request, std::function<bool()> gone = kNeverGone) {
    std::promise<Admit> promise;
    result = promise.get_future();
    thread = std::thread([&admission, request = std::move(request), gone = std::move(gone),
                          promise = std::move(promise)]() mutable {
      promise.set_value(admission.acquire(request, gone));
    });
  }
  Waiter(const Waiter&) = delete;
  Waiter& operator=(const Waiter&) = delete;
  ~Waiter() {
    if (thread.joinable()) {
      thread.join();
    }
  }
  bool done_within(std::chrono::milliseconds limit) {
    return result.wait_for(limit) == std::future_status::ready;
  }
  Admit get() { return result.get(); }
};

// A request that must stay waiting: no answer within a quarter second.
bool still_waiting(Waiter& waiter) { return !waiter.done_within(250ms); }

TEST(Admission, RefusesAnImpossibleShape) {
  EXPECT_THROW(Admission(0, 0), std::invalid_argument);
  EXPECT_THROW(Admission(2, 3), std::invalid_argument);
}

TEST(Admission, AdmitsUpToTheSlotCountAtOnce) {
  Admission admission(3, 0);
  for (const char* ref : {"a", "b", "c"}) {
    EXPECT_EQ(admission.acquire(backlog(ref), kNeverGone), Admit::kAdmitted);
  }
  const auto snap = admission.snapshot();
  EXPECT_EQ(snap.running, 3U);
  EXPECT_EQ(snap.waiting, 0U);
}

TEST(Admission, HoldsTheFreshSlotsUnderAFullBacklog) {
  Admission admission(4, 2);
  EXPECT_EQ(admission.acquire(backlog("b1"), kNeverGone), Admit::kAdmitted);
  EXPECT_EQ(admission.acquire(backlog("b2"), kNeverGone), Admit::kAdmitted);
  Waiter third(admission, backlog("b3"));
  EXPECT_TRUE(still_waiting(third)) << "a third backlog video took a slot held for fresh ones";
  // Both held slots are there for fresh videos, immediately.
  EXPECT_EQ(admission.acquire(fresh("f1"), kNeverGone), Admit::kAdmitted);
  EXPECT_EQ(admission.acquire(fresh("f2"), kNeverGone), Admit::kAdmitted);
  admission.release("b1");
  ASSERT_TRUE(third.done_within(2s));
  EXPECT_EQ(third.get(), Admit::kAdmitted);
}

TEST(Admission, AFreshVideoGoesBeforeAWaitingBacklogVideo) {
  Admission admission(2, 0);
  EXPECT_EQ(admission.acquire(backlog("a"), kNeverGone), Admit::kAdmitted);
  EXPECT_EQ(admission.acquire(backlog("b"), kNeverGone), Admit::kAdmitted);
  Waiter queued_backlog(admission, backlog("c"));
  ASSERT_TRUE(still_waiting(queued_backlog));
  Waiter queued_fresh(admission, fresh("f"));
  ASSERT_TRUE(still_waiting(queued_fresh));
  admission.release("a");
  ASSERT_TRUE(queued_fresh.done_within(2s));
  EXPECT_EQ(queued_fresh.get(), Admit::kAdmitted);
  EXPECT_TRUE(still_waiting(queued_backlog));
  admission.release("b");
  ASSERT_TRUE(queued_backlog.done_within(2s));
  EXPECT_EQ(queued_backlog.get(), Admit::kAdmitted);
}

TEST(Admission, ASoloRequestWaitsForAnEmptyEngine) {
  Admission admission(4, 0);
  EXPECT_EQ(admission.acquire(backlog("a"), kNeverGone), Admit::kAdmitted);
  Waiter solo(admission, backlog("s", true));
  EXPECT_TRUE(still_waiting(solo));
  admission.release("a");
  ASSERT_TRUE(solo.done_within(2s));
  EXPECT_EQ(solo.get(), Admit::kAdmitted);
}

TEST(Admission, NothingStartsWhileASoloRequestRuns) {
  Admission admission(4, 0);
  EXPECT_EQ(admission.acquire(backlog("s", true), kNeverGone), Admit::kAdmitted);
  Waiter other(admission, fresh("f"));
  EXPECT_TRUE(still_waiting(other));
  admission.release("s");
  ASSERT_TRUE(other.done_within(2s));
  EXPECT_EQ(other.get(), Admit::kAdmitted);
}

TEST(Admission, AWaitingSoloRequestHoldsTheLineAgainstLaterOnes) {
  Admission admission(4, 0);
  EXPECT_EQ(admission.acquire(backlog("a"), kNeverGone), Admit::kAdmitted);
  Waiter solo(admission, backlog("s", true));
  ASSERT_TRUE(still_waiting(solo));
  Waiter later(admission, backlog("late"));
  EXPECT_TRUE(still_waiting(later)) << "a later request started past a waiting solo request";
  admission.release("a");
  ASSERT_TRUE(solo.done_within(2s));
  EXPECT_EQ(solo.get(), Admit::kAdmitted);
  EXPECT_TRUE(still_waiting(later));
  admission.release("s");
  ASSERT_TRUE(later.done_within(2s));
  EXPECT_EQ(later.get(), Admit::kAdmitted);
}

TEST(Admission, AnswersFullWhenMoreThanSlotsRequestsWait) {
  Admission admission(2, 0);
  EXPECT_EQ(admission.acquire(backlog("r1"), kNeverGone), Admit::kAdmitted);
  EXPECT_EQ(admission.acquire(backlog("r2"), kNeverGone), Admit::kAdmitted);
  Waiter w1(admission, backlog("w1"));
  Waiter w2(admission, backlog("w2"));
  ASSERT_TRUE(still_waiting(w1));
  ASSERT_TRUE(still_waiting(w2));
  EXPECT_EQ(admission.snapshot().waiting, 2U);
  EXPECT_EQ(admission.acquire(backlog("w3"), kNeverGone), Admit::kFull);
  EXPECT_EQ(admission.snapshot().waiting, 2U);
  admission.release("r1");
  admission.release("r2");
  ASSERT_TRUE(w1.done_within(2s));
  ASSERT_TRUE(w2.done_within(2s));
}

TEST(Admission, RefusesTheSameVideoTwice) {
  Admission admission(2, 0);
  EXPECT_EQ(admission.acquire(backlog("a"), kNeverGone), Admit::kAdmitted);
  EXPECT_EQ(admission.acquire(backlog("a"), kNeverGone), Admit::kDuplicate);
  admission.release("a");
  EXPECT_EQ(admission.acquire(backlog("a"), kNeverGone), Admit::kAdmitted);
}

TEST(Admission, CancelReachesAWaitingRequest) {
  Admission admission(1, 0);
  EXPECT_EQ(admission.acquire(backlog("a"), kNeverGone), Admit::kAdmitted);
  Waiter waiting(admission, backlog("w"));
  ASSERT_TRUE(still_waiting(waiting));
  EXPECT_EQ(admission.cancel("w"), CancelWhere::kWaiting);
  ASSERT_TRUE(waiting.done_within(2s));
  EXPECT_EQ(waiting.get(), Admit::kGone);
  EXPECT_EQ(admission.snapshot().waiting, 0U);
}

TEST(Admission, CancelOfARunningRequestIsSeenNotApplied) {
  Admission admission(1, 0);
  EXPECT_EQ(admission.acquire(backlog("a"), kNeverGone), Admit::kAdmitted);
  EXPECT_FALSE(admission.cancelled("a"));
  EXPECT_EQ(admission.cancel("a"), CancelWhere::kRunning);
  EXPECT_TRUE(admission.cancelled("a"));
  EXPECT_EQ(admission.cancel("nobody"), CancelWhere::kUnknown);
  admission.release("a");
  EXPECT_FALSE(admission.cancelled("a"));
}

TEST(Admission, AWaitingRequestLeavesWhenItsCallerIsGone) {
  Admission admission(1, 0);
  EXPECT_EQ(admission.acquire(backlog("a"), kNeverGone), Admit::kAdmitted);
  std::atomic<bool> gone{false};
  Waiter waiting(admission, backlog("w"), [&gone] { return gone.load(); });
  ASSERT_TRUE(still_waiting(waiting));
  gone = true;
  ASSERT_TRUE(waiting.done_within(2s));
  EXPECT_EQ(waiting.get(), Admit::kGone);
}

TEST(Admission, DrainingTurnsWaitingAndNewRequestsAway) {
  Admission admission(1, 0);
  EXPECT_EQ(admission.acquire(backlog("a"), kNeverGone), Admit::kAdmitted);
  Waiter waiting(admission, backlog("w"));
  ASSERT_TRUE(still_waiting(waiting));
  admission.begin_drain();
  ASSERT_TRUE(waiting.done_within(2s));
  EXPECT_EQ(waiting.get(), Admit::kDraining);
  EXPECT_EQ(admission.acquire(backlog("n"), kNeverGone), Admit::kDraining);
  EXPECT_FALSE(admission.wait_idle(100ms));
  admission.release("a");
  EXPECT_TRUE(admission.wait_idle(2s));
}

}  // namespace
