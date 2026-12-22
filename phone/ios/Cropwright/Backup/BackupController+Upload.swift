import Foundation
@preconcurrency import OPPhoneCore

/// Handing the due files to the uploader.
extension BackupController {
  // MARK: Upload

  /// Hands the core's due uploads to the uploader while the path and the switches allow it. A file the
  /// system removed from Caches is exported again; the core already knows its hashes, and a file that
  /// changed is refused by the server and goes back to be hashed again.
  func upload(_ cancel: CancelToken) async throws {
    guard !isShutDown else { return }
    work.begin()
    defer { work.end() }
    // One round at a time: a call that comes while another runs makes it look again before it ends.
    guard !uploading else {
      uploadAgain = true
      return
    }
    uploading = true
    defer { uploading = false }
    repeat {
      uploadAgain = false
      try await uploadDue(cancel)
    } while uploadAgain && !cancel.isCancelled()
  }

  private func uploadDue(_ cancel: CancelToken) async throws {
    let policy = NetworkPolicy(settings: parts.settings)
    let path = parts.network.current
    guard policy.mayUpload(on: path) else { return }
    let backup = parts.backup
    let inFlight = await parts.uploader.inFlight()
    // A force-quit makes the system cancel the session's tasks without telling the core: what the core
    // holds as in flight and the session no longer has goes back to the queue (and is planned below).
    _ = try backup.resetStaleUploads(live: inFlight.map { UploadKey(localRef: $0.localRef, kind: $0.kind) })
    for plan in try backup.dueUploads(now: nowSeconds, limit: Self.uploadWindow) {
      if cancel.isCancelled() || isShutDown { break }
      let key = ResourceKey(localRef: plan.localRef, kind: plan.kind)
      guard !inFlight.contains(key) else { continue }
      if !parts.exporter.holds(key) {
        guard let identifier = await identifier(of: key.localRef) else { continue }
        do {
          _ = try await readFile(key, identifier: identifier, network: policy.mayFetchFromICloud(on: path))
        } catch {
          if isShutDown || cancel.isCancelled() { break }
          let failure = error as? ExportFailure ?? .failed
          _ = try backup.uploadFailed(localRef: key.localRef, kind: key.kind, now: nowSeconds, error: failure.sentence)
          continue
        }
      }
      let request = try await backup.uploadRequest(localRef: key.localRef, kind: key.kind, cancel: cancel)
      try parts.uploader.enqueue(key, request: request, policy: policy)
      transfers.hand(key)
      movedSinceBegin = true
    }
  }

  /// The most uploads one pass hands to the system's session.
  static let uploadWindow: UInt32 = 200

  var nowSeconds: Int64 { Int64(parts.clock().timeIntervalSince1970) }
}
