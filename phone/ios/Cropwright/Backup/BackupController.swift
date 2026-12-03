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

  init(parts: BackupParts) {
    self.parts = parts
    access = parts.scanner.reader.access()
  }

  /// Asks for full access; limited access backs up only the photos the person chose.
  func requestAccess() async {
    access = await parts.scanner.reader.requestAccess()
  }

  /// One pass. A pass that is already running is not started twice.
  func run(_ trigger: BackupTrigger) async {
    guard phase != .running else { return }
    access = parts.scanner.reader.access()
    guard access.canRead else {
      phase = .idle
      return
    }
    phase = .running
    do {
      try await list(parts.history.read())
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
    let backup = parts.backup
    let resources = listing.resources
    try await Self.offMain { _ = try backup.list(resources: resources) }
  }

  /// Runs a synchronous core call (a store transaction over many rows) away from the main actor.
  @concurrent nonisolated static func offMain(_ work: @escaping @Sendable () throws -> Void) async throws {
    try work()
  }
}
