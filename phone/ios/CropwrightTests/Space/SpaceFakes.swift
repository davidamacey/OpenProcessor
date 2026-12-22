import Foundation
@preconcurrency import OPPhoneCore
import SQLite3
import Synchronization

@testable import Cropwright

/// Deletes from the fake library as PhotoKit would, records each call, and can say no to the system's question.
final class FakeDeleter: LibraryDeleter {
  struct State {
    var calls: [[String]] = []
    var declineFrom: Int?
    var failFrom: Int?
    var deletesBeforeFailing = false
    /// Runs before the call with this index is answered: what happens on the phone meanwhile.
    var meanwhile: [Int: @Sendable () -> Void] = [:]
  }

  /// PhotoKit's own failure, or (when the assets went all the same) an app killed before it heard of the deletion.
  struct Failure: Error {}

  let state = Mutex(State())
  let library: FakeLibrary

  init(library: FakeLibrary) {
    self.library = library
  }

  var calls: [[String]] { state.withLock { $0.calls } }

  /// The call with this index (from 0) and every one after it is declined.
  func decline(from call: Int) { state.withLock { $0.declineFrom = call } }

  /// The call with this index and every one after it fails; `deleting`: the assets are gone all the same.
  func fail(from call: Int, deleting: Bool = false) {
    state.withLock {
      $0.failFrom = call
      $0.deletesBeforeFailing = deleting
    }
  }

  func during(call: Int, _ act: @escaping @Sendable () -> Void) { state.withLock { $0.meanwhile[call] = act } }

  func delete(_ identifiers: [String]) async throws -> Set<String> {
    let (index, now) = state.withLock { state in
      state.calls.append(identifiers)
      return (state.calls.count - 1, state)
    }
    now.meanwhile[index]?()
    if let first = now.declineFrom, index >= first { throw DeletionDeclined() }
    let fails = now.failFrom.map { index >= $0 } ?? false
    if !fails || now.deletesBeforeFailing {
      for identifier in identifiers { library.remove(identifier) }
    }
    if fails { throw Failure() }
    return Set(identifiers)
  }
}

/// A backup rig whose assets are all backed up and proved (the stub server holds what it is sent), with the
/// space and delete-sync controllers over it. "Now" is 40 days after the assets were made.
@MainActor
final class SpaceRig {
  nonisolated static let now = LibraryAsset.day.addingTimeInterval(40 * 86_400)

  let rig: BackupRig
  let deleter: FakeDeleter
  let space: SpaceController
  let sync: DeleteSyncController

  init(_ assets: [LibraryAsset], scenario: StubScenario = .full) async throws {
    let made = try BackupRig(assets, scenario: scenario)
    let fake = FakeDeleter(library: made.library)
    let parts = made.controller.parts
    rig = made
    deleter = fake
    let shared = SpaceParts(
      backup: made.backup, scanner: parts.scanner, deleter: fake, settings: parts.settings, clock: { SpaceRig.now })
    space = SpaceController(parts: shared)
    sync = DeleteSyncController(parts: shared)
    try await backUpAndProve()
  }

  var settings: DeviceSettings { rig.controller.parts.settings }

  /// The pass lists, hashes and checks; the stub server then takes each queued file and proves it.
  func backUpAndProve() async throws {
    await rig.runWithoutUploading()
    let ledger = CoreLedger(backup: rig.backup)
    while case let plans = try rig.queued(), !plans.isEmpty {
      for plan in plans {
        let key = ResourceKey(localRef: plan.localRef, kind: plan.kind)
        try ledger.started(key)
        _ = try ledger.answered(SentFile(key: key, sha256: plan.sha256), reply: .accepted(), now: 0)
      }
    }
    _ = try await rig.backup.verify(cancel: CancelToken())
  }

  /// A second view of the same store whose server refuses everything.
  func refusingBackup() throws -> Backup {
    try Core.openStub(
      dataDir: rig.stub.folder.appendingPathComponent("data").path,
      cacheDir: rig.stub.folder.appendingPathComponent("cache").path, deviceId: "test-device", scenario: .refusing
    ).backup()
  }

  /// What the server's feed would do for these assets: mark them erased there (the store's own update).
  func markServerDeleted(_ identifiers: [String]) throws {
    var handle: OpaquePointer?
    let file = rig.stub.folder.appendingPathComponent("data/phone.sqlite").path
    guard sqlite3_open(file, &handle) == SQLITE_OK else { throw SpaceRigError.sqlite }
    defer { sqlite3_close(handle) }
    for identifier in identifiers {
      let ref = LibraryScanner.localRef(of: identifier)
      let sql = "UPDATE local_assets SET state = 'server_deleted' WHERE local_ref = '\(ref)'"
      guard sqlite3_exec(handle, sql, nil, nil, nil) == SQLITE_OK else { throw SpaceRigError.sqlite }
    }
  }

  /// A pass that reads the library's change history (so a deletion on the phone reaches the core).
  func pass() async { await rig.runWithoutUploading() }
}

enum SpaceRigError: Error { case sqlite }

extension LibraryAsset {
  /// Made `daysAgo` days before `SpaceRig.now`.
  static func still(_ identifier: String, daysAgo: Double) -> LibraryAsset {
    let made = SpaceRig.now.addingTimeInterval(-daysAgo * 86_400)
    return LibraryAsset(identifier: identifier, created: made, modified: made, kinds: [.photo])
  }
}
