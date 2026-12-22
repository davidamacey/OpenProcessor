import Foundation
@preconcurrency import OPPhoneCore

/// What happens to a backup over its life: sending becomes possible again, the server refuses the key, the export
/// budget leaves files behind, and the library is left.
extension BackupController {
  /// The path or a switch changed: the status card follows, and when sending becomes possible while files wait, one
  /// pass starts.
  func sendingMayHaveChanged() {
    // Every write of a setting is heard here, so the path is assigned only when it differs.
    let current = parts.network.current
    if path != current { path = current }
    let may = NetworkPolicy(settings: parts.settings).mayUpload(on: path)
    let became = may && !maySend
    maySend = may
    guard became, !isShutDown, !isPaused, (try? parts.backup.status())?.waiting ?? 0 > 0 else { return }
    if phase == .running {
      resumeWanted = true
    } else {
      Task { await run(.appOpen) }
    }
  }

  /// Files the core would hand out for export now (a failed one waits out its back-off first).
  var waitsForExport: Bool {
    !((try? parts.backup.toExport(now: nowSeconds, limit: 1)) ?? []).isEmpty
  }

  /// Whether the pass that ended leaves room for another: a finished one once nothing is in flight (the settling of
  /// the round follows it otherwise), a failed one only when sending became possible while it ran.
  var mayBeFollowed: Bool {
    switch phase {
    case .finished: transfers.pending == 0
    case .failed: resumeWanted
    default: false
    }
  }

  /// Whether a pass is to follow the one that ended: sending is allowed, and either it became so while the pass ran
  /// or the export budget left files behind and the last pass exported or sent something. A pass that moved nothing
  /// (iCloud-only originals, a full disk, files in back-off) is not repeated.
  func anotherPassHelps(_ cancel: CancelToken) -> Bool {
    guard !isShutDown, !isPaused, !cancel.isCancelled(), !(automaticPass && parts.lowPower()),
      NetworkPolicy(settings: parts.settings).mayUpload(on: parts.network.current)
    else { return false }
    return resumeWanted || (movedSinceBegin && waitsForExport)
  }

  /// A refused key (401) is an iPhone the server forgot, or whose key it ended.
  func noteRefusedKey(_ error: any Error) {
    if case PhoneError.Refused(let status, _, _) = error, status == 401 { needsReconnect = true }
  }

  /// Ends the backup for good, before its library is left: nothing new starts, the report on its way is let through
  /// (it has to land before the server forgets this iPhone), what runs is cancelled with the session's uploads, and
  /// the call returns once nothing here writes to the store or calls the server any more, or after the bound.
  func shutDown() async {
    isShutDown = true
    pulse?.cancel()
    await reports.wait(atMost: parts.leaveBound)
    end()
    await work.wait(atMost: parts.leaveBound)
    await parts.uploader.cancelInFlight()
  }

  /// Ends the backup without waiting for it, for one that is dropped.
  func end() {
    isShutDown = true
    pulse?.cancel()
    running?.cancel()
    ending.cancel()
    for read in reads { read.cancel() }
    stopRecheck()
    settlement?.cancel()
  }
}
