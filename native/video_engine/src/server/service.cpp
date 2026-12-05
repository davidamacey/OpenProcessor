#include "server/service.hpp"

#include <algorithm>
#include <string>
#include <thread>
#include <utility>

#include "server/event_queue.hpp"
#include "server/request_check.hpp"
#include "server/status.hpp"

namespace op::video_engine {

namespace {

// How often a running call looks at Cancel, a gone client and the drain.
constexpr std::chrono::milliseconds kTick{50};

// Gives the slot back when the call ends, however it ends.
class SlotLease {
 public:
  SlotLease(Admission& admission, std::string video_ref)
      : admission_(admission), video_ref_(std::move(video_ref)) {}
  SlotLease(const SlotLease&) = delete;
  SlotLease& operator=(const SlotLease&) = delete;
  ~SlotLease() { admission_.release(video_ref_); }

 private:
  Admission& admission_;
  std::string video_ref_;
};

::grpc::Status refused(::grpc::StatusCode code, const std::string& why) {
  return ::grpc::Status(code, why);
}

// Why the call ended without a finish: the idle watch cancelled it, or the client went away.
::grpc::Status call_gone(const IdleWatch::Entry& watch) {
  return watch.fired() ? refused(::grpc::StatusCode::DEADLINE_EXCEEDED,
                                 "no progress to the client; the slot was released")
                       : refused(::grpc::StatusCode::CANCELLED, "the client went away");
}

}  // namespace

EngineService::EngineService(VideoPipeline& pipeline, Admission& admission, ServiceOptions options)
    : pipeline_(pipeline),
      admission_(admission),
      options_(std::move(options)),
      idle_watch_(options_.idle_timeout) {}

v1::EngineStatus EngineService::status() const {
  return build_engine_status(pipeline_.facts(), admission_.snapshot(), draining_.load());
}

ServiceCounts EngineService::counts() const {
  return ServiceCounts{admission_.snapshot().running, idle_watch_.released()};
}

::grpc::Status EngineService::Status(::grpc::ServerContext* /*context*/,
                                     const v1::StatusRequest* /*request*/,
                                     v1::EngineStatus* reply) {
  *reply = status();
  return ::grpc::Status::OK;
}

::grpc::Status EngineService::Cancel(::grpc::ServerContext* /*context*/,
                                     const v1::CancelRequest* request, v1::CancelReply* /*reply*/) {
  if (admission_.cancel(request->video_ref()) == CancelWhere::kUnknown) {
    return refused(::grpc::StatusCode::NOT_FOUND, "no video " + request->video_ref());
  }
  // The flag is seen by a call that polls; one blocked writing to a client that does not read never
  // polls, so its context is cancelled too.
  idle_watch_.cancel_video(request->video_ref());
  return ::grpc::Status::OK;
}

::grpc::Status EngineService::Analyse(::grpc::ServerContext* context,
                                      const v1::AnalyseRequest* request,
                                      ::grpc::ServerWriter<v1::AnalyseEvent>* writer) {
  if (const auto invalid = check_request(*request, options_.media_roots)) {
    return refused(::grpc::StatusCode::INVALID_ARGUMENT, *invalid);
  }
  if (const v1::EngineStatus now = status(); !now.ready()) {
    return refused(::grpc::StatusCode::UNAVAILABLE, now.not_ready_reason());
  }
  const std::string& ref = request->video_ref();
  const AdmissionRequest ask{ref, request->priority(), request->solo()};
  switch (admission_.acquire(ask, [context] { return context->IsCancelled(); })) {
    case Admit::kAdmitted:
      break;
    case Admit::kFull:
      return refused(::grpc::StatusCode::RESOURCE_EXHAUSTED,
                     "every slot is busy and the waiting line is full");
    case Admit::kDuplicate:
      return refused(::grpc::StatusCode::ALREADY_EXISTS,
                     "video " + ref + " is already in the engine");
    case Admit::kGone:
      return refused(::grpc::StatusCode::CANCELLED, "cancelled while waiting for a slot");
    case Admit::kDraining:
      return refused(::grpc::StatusCode::UNAVAILABLE, "the engine is draining");
  }
  const SlotLease lease(admission_, ref);
  IdleWatch::Entry watch(idle_watch_, context, ref);
  if (admission_.cancelled(ref)) {
    return refused(::grpc::StatusCode::CANCELLED, "cancelled before the video started");
  }
  EventQueue queue;
  SubmitResult submitted = pipeline_.submit(SlotJob{*request}, queue);
  const auto give_up = std::chrono::steady_clock::now() + options_.slot_wait;
  while (submitted == SubmitResult::kNoFreeSlot && std::chrono::steady_clock::now() < give_up &&
         !admission_.cancelled(ref) && !context->IsCancelled()) {
    std::this_thread::sleep_for(kTick);
    submitted = pipeline_.submit(SlotJob{*request}, queue);
  }
  switch (submitted) {
    case SubmitResult::kStarted:
      break;
    case SubmitResult::kNoFreeSlot:
      return refused(::grpc::StatusCode::UNAVAILABLE, "the pipeline has no free slot");
    case SubmitResult::kDuplicate:
      return refused(::grpc::StatusCode::ALREADY_EXISTS, "the pipeline already runs " + ref);
    case SubmitResult::kNotReady:
      return refused(::grpc::StatusCode::UNAVAILABLE, "the pipeline is not ready");
  }
  return stream(context, watch, ref, queue, writer);
}

::grpc::Status EngineService::stream(::grpc::ServerContext* context, IdleWatch::Entry& watch,
                                     const std::string& video_ref, EventQueue& queue,
                                     ::grpc::ServerWriter<v1::AnalyseEvent>* writer) {
  for (;;) {
    if (admission_.cancelled(video_ref)) {
      pipeline_.cancel(video_ref);
      return refused(::grpc::StatusCode::CANCELLED, "cancelled by Cancel");
    }
    if (context->IsCancelled()) {
      pipeline_.cancel(video_ref);
      return call_gone(watch);
    }
    if (force_stop_.load()) {
      pipeline_.cancel(video_ref);
      return refused(::grpc::StatusCode::UNAVAILABLE, "the engine stopped before the window ended");
    }
    v1::AnalyseEvent event;
    switch (queue.pop(event, kTick)) {
      case EventQueue::Pop::kTimeout:
        continue;
      case EventQueue::Pop::kOverflow:
        pipeline_.cancel(video_ref);
        return refused(::grpc::StatusCode::RESOURCE_EXHAUSTED,
                       "the pipeline queued more events than its backpressure allows");
      case EventQueue::Pop::kEvent:
        break;
    }
    const bool window = event.has_window_end();
    const bool finished = event.has_refusal() || (window && event.window_end().done());
    const double window_end_s = window ? event.window_end().end_s() : 0.0;
    if (!writer->Write(event)) {
      pipeline_.cancel(video_ref);
      return admission_.cancelled(video_ref)
                 ? refused(::grpc::StatusCode::CANCELLED, "cancelled by Cancel")
                 : call_gone(watch);
    }
    watch.progress();
    if (finished) {
      return ::grpc::Status::OK;
    }
    if (window) {
      pipeline_.window_delivered(video_ref);
      if (draining_.load()) {
        pipeline_.cancel(video_ref);
        return refused(::grpc::StatusCode::UNAVAILABLE,
                       "the engine is draining; resume at " + std::to_string(window_end_s) + " s");
      }
    }
  }
}

void EngineService::begin_drain() {
  draining_.store(true);
  admission_.begin_drain();
}

bool EngineService::drain(std::chrono::milliseconds grace) {
  begin_drain();
  if (admission_.wait_idle(grace)) {
    return true;
  }
  force_stop_.store(true);
  [[maybe_unused]] const bool ended = admission_.wait_idle(std::chrono::seconds(5));
  return false;
}

}  // namespace op::video_engine
