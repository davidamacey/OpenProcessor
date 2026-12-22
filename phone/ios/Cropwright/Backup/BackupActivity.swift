import Foundation

/// How one upload of the background session ended.
enum UploadEnd: Equatable, Sendable {
  /// The server took the file (a 2xx).
  case accepted
  /// The server refused it, or the connection broke: the core recorded it as failed and tries it again after its
  /// back-off.
  case failed
  /// The app cancelled it (Pause, sign-out), or the photo was edited while its file was on the way: what the photo is
  /// now is still to be sent, and it is no failure.
  case cancelled
}

/// The uploads handed to the system's session in the round under way: how many were handed over, how many have
/// ended and how many of those failed. The session carries them while the app is suspended, so this is what the
/// status card counts "N of M" from.
struct Transfers: Equatable, Sendable {
  private(set) var handed = 0
  private(set) var ended = 0
  private(set) var failed = 0

  /// Handed over and not ended yet.
  var pending: Int { handed - ended }

  /// A file went to the session. A new pass starts a new round (`Transfers()`) when none is under way; the clips
  /// that wait for their stills are handed over later in the same round, so the count goes on.
  mutating func hand() {
    handed += 1
  }

  mutating func end(_ end: UploadEnd) {
    switch end {
    case .accepted: ended += 1
    case .failed:
      ended += 1
      failed += 1
    case .cancelled: handed = max(ended, handed - 1)
    }
  }

  /// The session still held uploads when the app started again: they belong to the round of an earlier launch.
  mutating func adopt(held: Int) {
    guard held > pending else { return }
    handed = ended + held
  }
}

/// What the Backup tab says a pass is doing now, from the stage of the pass and its transfers.
enum BackupActivity: Equatable {
  /// Listing the library, exporting and checking what the server holds.
  case preparing
  /// "Backing up 3 of 28": the files the session has ended of the files handed to it.
  case sending(done: Int, total: Int)
  /// Every file is sent; the server's answers are being checked.
  case processing

  /// Where a pass is.
  enum Stage: Equatable, Sendable {
    case idle, preparing, sending, processing
  }

  /// `nil` when nothing is going on. A transfer in flight counts whatever the stage: the session goes on after the
  /// pass that handed the files over has ended.
  static func of(stage: Stage, transfers: Transfers) -> BackupActivity? {
    if transfers.pending > 0 { return .sending(done: transfers.ended, total: transfers.handed) }
    switch stage {
    case .idle: return nil
    case .preparing: return .preparing
    case .sending, .processing: return .processing
    }
  }

  var words: String {
    switch self {
    case .preparing: return String(localized: "Preparing to back up")
    case .sending(let done, let total): return String(localized: "Backing up \(done) of \(total)")
    case .processing: return String(localized: "Processing on the server")
    }
  }

  /// The share done, for the progress bar of a transfer.
  var fraction: Double? {
    guard case .sending(let done, let total) = self, total > 0 else { return nil }
    return Double(done) / Double(total)
  }
}
