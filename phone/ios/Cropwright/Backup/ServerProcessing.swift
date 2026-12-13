import Foundation
@preconcurrency import OPPhoneCore

/// What the last verify said of the files the server holds safely and has not finished with. They are neither sent
/// again nor offered for deletion; the phone asks again after the time the server named, and says why when the server
/// is held up (its photo engine is down, a database is busy).
struct ServerProcessing: Equatable, Sendable {
  /// How many files the last verify found still processing.
  var count: UInt64 = 0
  /// The server's own sentence for a hold-up, when it gave one.
  var reason: String?
  /// How long to wait before verifying again; `nil` when nothing is processing.
  var recheckAfter: Duration?

  /// Nothing is processing.
  init() {}

  init(_ summary: VerifySummary) {
    count = summary.processing
    guard count > 0 else { return }
    reason = summary.processingReason.flatMap { $0.isEmpty ? nil : $0 }
    recheckAfter = .seconds(Int(summary.recheckAfterS ?? Self.fallbackSeconds))
  }

  /// The server always names the wait while files process; an answer that does not still gets asked again.
  static let fallbackSeconds: UInt32 = 60

  /// How long one run of rechecks goes on before it stops and leaves the next look to the next pass.
  static let recheckLimit: Duration = .seconds(30 * 60)
}
