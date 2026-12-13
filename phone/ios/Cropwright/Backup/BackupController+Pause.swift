import Foundation
@preconcurrency import OPPhoneCore

/// Pause backup, the question before a large Back up now, and why the backup is not sending.
extension BackupController {
  /// Why the backup is not sending, for the status card.
  var reason: BackupReason? {
    BackupReason.of(
      paused: isPaused, busy: phase == .running || transfers.pending > 0, waiting: status?.waiting ?? 0, path: path,
      policy: NetworkPolicy(settings: parts.settings))
  }

  /// Back up now on a large backup asks first (`needsConfirmation`); this is the count it shows: what the
  /// core already holds waiting plus the assets of the scope it has not listed yet. An estimate, read
  /// without listing anything.
  func pendingEstimate() async -> Int {
    let assets = await parts.scanner.count(in: scope)
    return Self.pending(assets: assets, status: try? parts.backup.status())
  }

  static func pending(assets: Int, status: BackupStatus?) -> Int {
    guard let status else { return assets }
    let known = Int(clamping: status.backedUp + status.onServer + status.waiting + status.failed)
    return Int(clamping: status.waiting) + max(0, assets - known)
  }

  /// From this many photos and videos, Back up now asks before it starts.
  static let confirmAbove = 100

  static func needsConfirmation(pending: Int) -> Bool { pending >= confirmAbove }

  /// A page of the files left to back up, from the local queue.
  func leftPage(after: String?, limit: UInt32 = 50) -> WaitingPage? {
    try? parts.backup.waiting(after: after, limit: limit)
  }
}
