// The batch CLI's two halves: a feeder thread that submits the list and the calling thread that
// drains the events. The feeder is a std::jthread, so leaving the scope by any path (a normal
// return or an exception thrown from the drain) requests stop and joins it. A plain std::thread
// left joinable calls std::terminate (https://en.cppreference.com/w/cpp/thread/thread/~thread),
// which printed "terminate called without an active exception"; jthread's destructor requests stop
// and joins (https://en.cppreference.com/w/cpp/thread/jthread/~jthread). The feeder must observe
// the stop token in every wait, or the join would block until its own deadline.
#pragma once

#include <thread>
#include <utility>

namespace op::video_engine {

// Runs `feed(std::stop_token)` on a thread while `drain()` runs here; returns drain's result.
template <class Feed, class Drain>
auto feed_and_drain(Feed&& feed, Drain&& drain) {
  std::jthread feeder([&feed](std::stop_token stop) { feed(std::move(stop)); });
  return drain();
}

}  // namespace op::video_engine
