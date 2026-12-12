import Foundation

/// What choosing a scope would back up, for the question asked before anything is sent: how many photos and videos,
/// and how big they are as far as PhotoKit says. A resource whose size PhotoKit does not give (an original that is
/// only in iCloud, or any size before iOS 27) is counted in `unsized` and never guessed.
struct ScopeEstimate: Equatable, Sendable {
  var items: Int
  var bytes: UInt64
  var unsized: Int

  /// "43 items · about 1.2 GB", "43 items · at least 1.2 GB (size unknown for some)", "43 items · size unknown".
  var words: String {
    guard items > 0 else { return String(localized: "Nothing to back up in this choice") }
    let count = String(localized: "\(items) items")
    let size = ByteCountFormatter.string(fromByteCount: Int64(clamping: bytes), countStyle: .file)
    let part: String
    switch (bytes, unsized) {
    case (0, _): part = String(localized: "size unknown")
    case (_, 0): part = String(localized: "about \(size)")
    default: part = String(localized: "at least \(size), size unknown for some")
    }
    return count + " \u{00B7} " + part
  }
}
