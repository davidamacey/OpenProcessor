import Foundation
import Synchronization

/// Writes the chunks of a data request into a file and, when the task is cancelled, cancels the request. PhotoKit's
/// `writeData(for:toFile:options:)` cannot be cancelled; its `requestData` can.
/// https://developer.apple.com/documentation/photos/phassetresourcemanager/requestdata(for:options:datareceivedhandler:completionhandler:)
/// https://developer.apple.com/documentation/photos/phassetresourcemanager/canceldatarequest(_:)
enum DataRequestFile {
  /// `start` begins the request with a handler for each chunk and one for its end, and answers the request's id;
  /// `cancel` ends the request of that id.
  static func write<ID: Sendable>(
    to file: URL,
    start: (@escaping @Sendable (Data) -> Void, @escaping @Sendable ((any Error)?) -> Void) -> ID,
    cancel: @escaping @Sendable (ID) -> Void
  ) async throws {
    try Data().write(to: file)
    let sink = RequestSink<ID>(try FileHandle(forWritingTo: file), cancel: cancel)
    try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { continuation in
        guard sink.hold(continuation) else { return }
        sink.started(start({ sink.append($0) }, { sink.finish($0) }))
      }
    } onCancel: {
      sink.stop(CancellationError())
    }
  }
}

/// The file a request writes, its caller, and how it ends.
private final class RequestSink<ID: Sendable>: Sendable {
  private struct State {
    let handle: FileHandle
    var waiter: CheckedContinuation<Void, any Error>?
    var id: ID?
    /// Why the request was stopped from here; one stopped before its id is known is cancelled once it is.
    var stopped: (any Error)?
    var ended = false
  }

  private let state: Mutex<State>
  private let cancel: @Sendable (ID) -> Void

  init(_ handle: FileHandle, cancel: @escaping @Sendable (ID) -> Void) {
    state = Mutex(State(handle: handle))
    self.cancel = cancel
  }

  /// Keeps the caller waiting for the request's end; false when it was stopped before it started.
  func hold(_ waiter: CheckedContinuation<Void, any Error>) -> Bool {
    let stopped = state.withLock { state in
      if state.stopped == nil { state.waiter = waiter }
      return state.stopped
    }
    if let stopped { waiter.resume(throwing: stopped) }
    return stopped == nil
  }

  func started(_ id: ID) {
    let late = state.withLock { state in
      state.id = id
      return state.stopped != nil
    }
    if late { cancel(id) }
  }

  func append(_ data: Data) {
    let failure: (any Error)? = state.withLock { state in
      guard !state.ended else { return nil }
      do {
        try state.handle.write(contentsOf: data)
        return nil
      } catch {
        return error
      }
    }
    if let failure { stop(failure) }
  }

  /// Ends the request from here: the caller does not wait for PhotoKit to answer.
  func stop(_ error: any Error) {
    let id: ID? = state.withLock { state in
      guard !state.ended else { return nil }
      state.stopped = error
      return state.id
    }
    if let id { cancel(id) }
    finish(error)
  }

  /// The request's end, the first one only.
  func finish(_ error: (any Error)?) {
    let waiter: CheckedContinuation<Void, any Error>? = state.withLock { state in
      guard !state.ended else { return nil }
      state.ended = true
      try? state.handle.close()
      let waiter = state.waiter
      state.waiter = nil
      return waiter
    }
    if let error { waiter?.resume(throwing: error) } else { waiter?.resume() }
  }
}
