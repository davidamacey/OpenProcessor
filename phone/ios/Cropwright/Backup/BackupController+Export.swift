import Foundation
@preconcurrency import OPPhoneCore

/// Reading each asset of the scope into a file the core can hash, and asking the library what it holds.
extension BackupController {
  /// Exports what the core asks for in batches, has the core hash each file and ask the library which
  /// it holds; files of resources the library holds are removed at once. Stops when nothing is left to
  /// export, when the files waiting for upload reach the budget, or when cancelled.
  func exportAndCheck(_ cancel: CancelToken) async throws {
    let backup = parts.backup
    let network = NetworkPolicy(settings: parts.settings).mayFetchFromICloud(on: parts.network.current)
    var seen = Set<ResourceKey>()
    while !cancel.isCancelled() && !parts.exporter.overBudget {
      let batch = try backup.toExport(now: nowSeconds, limit: parts.exporter.batch).map {
        ResourceKey(localRef: $0.localRef, kind: $0.kind)
      }
      // A resource handed out twice in one pass made no progress: the next pass tries again.
      guard !batch.isEmpty, !seen.isSuperset(of: batch) else { break }
      seen.formUnion(batch)
      var exported: [ResourceKey] = []
      for key in batch where !cancel.isCancelled() {
        if try await export(key, network: network, cancel: cancel) {
          exported.append(key)
          movedSinceBegin = true
        }
      }
      _ = try await backup.check(cancel: cancel)
      let queued = Set(
        try backup.dueUploads(now: Int64.max, limit: ResourceExporter.queueWindow).map {
          ResourceKey(localRef: $0.localRef, kind: $0.kind)
        })
      for key in exported where !queued.contains(key) { parts.exporter.remove(key) }
      advance(to: min(55, reported + 5))
    }
  }

  /// Exports one resource and has the core hash it; a failure is recorded in the core (which waits
  /// before handing the resource out again) and the pass goes on.
  private func export(_ key: ResourceKey, network: Bool, cancel: CancelToken) async throws -> Bool {
    let backup = parts.backup
    guard let identifier = await identifier(of: key.localRef) else {
      if access == .full {
        _ = try backup.phoneDeleted(localRefs: [key.localRef], nowMs: LibraryScanner.milliseconds(parts.clock()))
      } else {
        try record(.assetGone, for: key)
      }
      return false
    }
    do {
      let file = try await readFile(key, identifier: identifier, network: network)
      _ = try await backup.hash(localRef: key.localRef, kind: key.kind, filePath: file.path)
      return true
    } catch {
      // A read that leaving or cancelling the pass ended is no failure of the file.
      guard !isShutDown, !cancel.isCancelled() else {
        parts.exporter.remove(key)
        return false
      }
      if let failure = error as? ExportFailure {
        try record(failure, for: key)
      } else {
        parts.exporter.remove(key)
        try record(.failed, for: key)
      }
    }
    return false
  }

  /// Writes one resource to its file, as a task that leaving the library cancels.
  func readFile(_ key: ResourceKey, identifier: String, network: Bool) async throws -> URL {
    guard !isShutDown else { throw CancellationError() }
    let exporter = parts.exporter
    let read = Task { try await exporter.export(key, identifier: identifier, network: network) }
    reads.insert(read)
    defer { reads.remove(read) }
    return try await read.value
  }

  private func record(_ failure: ExportFailure, for key: ResourceKey) throws {
    _ = try parts.backup.exportFailed(
      localRef: key.localRef, kind: key.kind, now: nowSeconds, code: failure.code, sentence: failure.sentence)
  }
}
