import Foundation
import Observation
@preconcurrency import OPPhoneCore

/// What starts a backup pass.
enum BackupTrigger: Equatable, Sendable {
  /// The app came to the foreground.
  case appOpen
  /// The person pressed Back up now.
  case now
}

/// The parts a pass uses, so a test or stub mode swaps one of them.
struct BackupParts {
  let backup: Backup
  let scanner: LibraryScanner
  let history: ChangeHistory
  let exporter: ResourceExporter
  let network: any NetworkWatch
  let settings: DeviceSettings
  var clock: @Sendable () -> Date = { Date() }
}

/// One backup pass: list the library into the core, export and hash what the core asks for, let the
/// core check and plan, upload, describe and report. The core decides at every step; this class moves
/// files and calls PhotoKit and the system.
@MainActor
@Observable
final class BackupController {
  enum Phase: Equatable {
    case idle
    case running
    case finished
    case failed(String)
  }

  private(set) var access: LibraryAccess
  private(set) var phase: Phase = .idle
  private(set) var status: BackupStatus?
  var scope: BackupScope = .everything

  let parts: BackupParts
  /// Which asset each reference stands for, from this pass's listings (the core keeps only references).
  private var identifiers: [String: String] = [:]
  private var wholeLibraryRead = false

  init(parts: BackupParts) {
    self.parts = parts
    access = parts.scanner.reader.access()
  }

  /// Asks for full access; limited access backs up only the photos the person chose.
  func requestAccess() async {
    access = await parts.scanner.reader.requestAccess()
  }

  /// One pass. A pass that is already running is not started twice; `cancel` stops it between steps
  /// and ends the core's calls, and whatever the core recorded stays for the next pass.
  func run(_ trigger: BackupTrigger, cancel: CancelToken = CancelToken()) async {
    guard phase != .running else { return }
    access = parts.scanner.reader.access()
    guard access.canRead else {
      phase = .idle
      return
    }
    phase = .running
    identifiers = [:]
    wholeLibraryRead = false
    do {
      try await list(parts.history.read())
      try await exportAndCheck(cancel)
      phase = .finished
    } catch {
      phase = .failed(AppModel.sentence(for: error))
    }
    refreshStatus()
  }

  func refreshStatus() {
    status = try? parts.backup.status()
  }

  // MARK: Listing

  /// Lists what changed since the saved token, or the whole scope, into the core, records what the
  /// phone deleted, and saves the token only once the core holds all of it.
  private func list(_ read: ChangeHistory.Read) async throws {
    let backup = parts.backup
    let nowMs = LibraryScanner.milliseconds(parts.clock())
    switch read {
    case .fullScan(let token):
      try await give(await parts.scanner.scan(scope))
      // Under limited access an asset the app cannot see is not a deleted one.
      if access == .full {
        let present = Array(await parts.scanner.allReferences().keys)
        try await Self.offMain { _ = try backup.reconcilePresent(allLocalRefs: present, nowMs: nowMs) }
      }
      parts.history.save(token)
    case .changes(let changes):
      if changes.albumsChanged && scope != .everything {
        try await give(await parts.scanner.scan(scope))
      } else {
        try await give(await parts.scanner.scan(changes.changed, in: scope))
      }
      if access == .full && !changes.deleted.isEmpty {
        let deleted = changes.deleted.map(LibraryScanner.localRef(of:))
        try await Self.offMain { _ = try backup.phoneDeleted(localRefs: deleted, nowMs: nowMs) }
      }
      parts.history.save(changes.token)
    }
  }

  private func give(_ listing: Listing) async throws {
    identifiers.merge(listing.identifiers) { _, new in new }
    let backup = parts.backup
    let resources = listing.resources
    try await Self.offMain { _ = try backup.list(resources: resources) }
  }

  // MARK: Export and check

  /// Exports what the core asks for in batches, has the core hash each file and ask the library which
  /// it holds; files of resources the library holds are removed at once. Stops when nothing is left to
  /// export, when the files waiting for upload reach the budget, or when cancelled.
  private func exportAndCheck(_ cancel: CancelToken) async throws {
    let backup = parts.backup
    let network = NetworkPolicy(settings: parts.settings).mayFetchFromICloud(on: parts.network.current)
    var seen = Set<ResourceKey>()
    while !cancel.isCancelled() && !parts.exporter.overBudget {
      let batch = try backup.toExport(now: nowSeconds, limit: ResourceExporter.batch).map {
        ResourceKey(localRef: $0.localRef, kind: $0.kind)
      }
      // A resource handed out twice in one pass made no progress: the next pass tries again.
      guard !batch.isEmpty, !seen.isSuperset(of: batch) else { break }
      seen.formUnion(batch)
      var exported: [ResourceKey] = []
      for key in batch where !cancel.isCancelled() {
        if try await export(key, network: network) { exported.append(key) }
      }
      _ = try await backup.check(cancel: cancel)
      let queued = Set(
        try backup.dueUploads(now: Int64.max, limit: ResourceExporter.queueWindow).map {
          ResourceKey(localRef: $0.localRef, kind: $0.kind)
        })
      for key in exported where !queued.contains(key) { parts.exporter.remove(key) }
    }
  }

  /// Exports one resource and has the core hash it; a failure is recorded in the core (which waits
  /// before handing the resource out again) and the pass goes on.
  private func export(_ key: ResourceKey, network: Bool) async throws -> Bool {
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
      let file = try await parts.exporter.export(key, identifier: identifier, network: network)
      _ = try await backup.hash(localRef: key.localRef, kind: key.kind, filePath: file.path)
      return true
    } catch let failure as ExportFailure {
      try record(failure, for: key)
    } catch {
      parts.exporter.remove(key)
      try record(.failed, for: key)
    }
    return false
  }

  private func record(_ failure: ExportFailure, for key: ResourceKey) throws {
    _ = try parts.backup.exportFailed(
      localRef: key.localRef, kind: key.kind, now: nowSeconds, code: failure.code, sentence: failure.sentence)
  }

  /// The asset of a reference: from this pass's listings, else from one read of the whole library.
  private func identifier(of localRef: String) async -> String? {
    if let known = identifiers[localRef] { return known }
    guard !wholeLibraryRead else { return nil }
    wholeLibraryRead = true
    identifiers.merge(await parts.scanner.allReferences()) { known, _ in known }
    return identifiers[localRef]
  }

  private var nowSeconds: Int64 { Int64(parts.clock().timeIntervalSince1970) }

  /// Runs a synchronous core call (a store transaction over many rows) away from the main actor.
  @concurrent nonisolated static func offMain(_ work: @escaping @Sendable () throws -> Void) async throws {
    try work()
  }
}
