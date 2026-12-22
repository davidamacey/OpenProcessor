import Foundation
@preconcurrency import OPPhoneCore
import Synchronization

@testable import Cropwright

/// A photo library in memory: its access, its assets, its albums and its change history.
final class FakeLibrary: LibraryReader, LibraryHistory {
  struct Change {
    let version: Int
    var changed: Set<String> = []
    var deleted: Set<String> = []
  }

  struct State {
    var access: LibraryAccess = .full
    var assets: [LibraryAsset] = []
    var albums: [String: Set<String>] = [:]
    var version = 0
    var log: [Change] = []
    /// Tokens older than this are past the history (`persistentChangeTokenExpired`).
    var oldestReachable = 0
    var scopeReads = 0
  }

  let state = Mutex(State())

  init(_ assets: [LibraryAsset] = [], access: LibraryAccess = .full) {
    state.withLock {
      $0.assets = assets
      $0.access = access
    }
  }

  func access() -> LibraryAccess { state.withLock { $0.access } }

  func requestAccess() async -> LibraryAccess { access() }

  func assets(in scope: BackupScope) -> [LibraryAsset] {
    state.withLock { $0.scopeReads += 1 }
    return members(of: scope)
  }

  private func members(of scope: BackupScope) -> [LibraryAsset] {
    state.withLock { state in
      switch scope {
      case .everything:
        return state.assets
      case .albums(let albums):
        let members = albums.reduce(into: Set<String>()) { $0.formUnion(state.albums[$1] ?? []) }
        return state.assets.filter { members.contains($0.identifier) }
      }
    }
  }

  func assets(withIdentifiers identifiers: Set<String>, in scope: BackupScope) -> [LibraryAsset] {
    members(of: scope).filter { identifiers.contains($0.identifier) }
  }

  func allIdentifiers() -> [String] { state.withLock { $0.assets.map(\.identifier) } }

  func count(in scope: BackupScope) -> Int { members(of: scope).count }

  func albums() -> [LibraryAlbum] {
    state.withLock { state in
      state.albums.keys.sorted().map { LibraryAlbum(id: $0, title: $0, count: state.albums[$0]?.count ?? 0) }
    }
  }

  func putInAlbum(_ album: String, _ identifiers: Set<String>) {
    state.withLock { $0.albums[album, default: []].formUnion(identifiers) }
  }

  func details(of identifiers: [String]) -> [AssetDetails] {
    state.withLock { state in
      state.assets.filter { identifiers.contains($0.identifier) }.map { asset in
        AssetDetails(
          identifier: asset.identifier, created: asset.created, latitude: 48.85, longitude: 2.35, altitude: 35,
          favourite: true, albums: state.albums.filter { $0.value.contains(asset.identifier) }.keys.sorted())
      }
    }
  }

  /// Adds an asset and logs it in the history.
  func add(_ asset: LibraryAsset) {
    state.withLock {
      $0.assets.append(asset)
      $0.version += 1
      $0.log.append(Change(version: $0.version, changed: [asset.identifier]))
    }
  }

  /// Deletes an asset; `logged: false` leaves the history without it (as when the token expired).
  func remove(_ identifier: String, logged: Bool = true) {
    state.withLock {
      $0.assets.removeAll { $0.identifier == identifier }
      $0.version += 1
      if logged { $0.log.append(Change(version: $0.version, deleted: [identifier])) }
    }
  }

  /// The history no longer reaches any token taken before now; the next token taken is a new one and reaches.
  func expireHistory() {
    state.withLock {
      $0.version += 1
      $0.oldestReachable = $0.version
    }
  }

  var scopeReads: Int { state.withLock { $0.scopeReads } }

  func currentToken() throws -> Data { state.withLock { Data(String($0.version).utf8) } }

  func changes(since token: Data) throws -> LibraryChanges {
    guard let since = Int(String(bytes: token, encoding: .utf8) ?? "") else { throw ChangeHistoryFailure.unreadable }
    return try state.withLock { state in
      guard since >= state.oldestReachable else { throw ChangeHistoryFailure.expired }
      var changes = LibraryChanges(token: Data(String(state.version).utf8))
      for change in state.log where change.version > since {
        changes.changed.subtract(change.deleted)
        changes.deleted.formUnion(change.deleted)
        changes.deleted.subtract(change.changed)
        changes.changed.formUnion(change.changed)
      }
      return changes
    }
  }
}

extension LibraryAsset {
  static let day = Date(timeIntervalSince1970: 1_780_000_000)

  static func still(_ identifier: String) -> LibraryAsset {
    LibraryAsset(identifier: identifier, created: day, modified: day, kinds: [.photo])
  }

  static func live(_ identifier: String) -> LibraryAsset {
    LibraryAsset(identifier: identifier, created: day, modified: day, kinds: [.photo, .pairedVideo])
  }

  static func edited(_ identifier: String) -> LibraryAsset {
    LibraryAsset(
      identifier: identifier, created: day, modified: day.addingTimeInterval(60),
      kinds: [.photo, .fullSizePhoto, .adjustmentData])
  }
}

/// Writes a few bytes per resource (different for each), counts the writes, and refuses an
/// iCloud-only asset unless the network is allowed.
final class FakeWriter: ResourceWriter {
  struct State {
    var writes: [ResourceKey] = []
    var icloudOnly: Set<String> = []
    var failing = false
    /// While set, a write waits before it writes.
    var held = false
    var waiting = 0
  }

  let state = Mutex(State())

  func write(_ kind: ResourceKind, of identifier: String, to file: URL, network: Bool) async throws {
    state.withLock { $0.waiting += 1 }
    while state.withLock({ $0.held }) { try await Task.sleep(for: .milliseconds(10)) }
    state.withLock { $0.waiting -= 1 }
    if state.withLock({ $0.failing }) { throw ExportFailure.failed }
    let refuse = state.withLock { !network && $0.icloudOnly.contains(identifier) }
    if refuse { throw ExportFailure.needsNetwork }
    try Data((identifier + "/" + kind.word).utf8).write(to: file)
    state.withLock { $0.writes.append(ResourceKey(localRef: LibraryScanner.localRef(of: identifier), kind: kind)) }
  }

  var writes: [ResourceKey] { state.withLock { $0.writes } }

  /// Every write fails from now on.
  func failEveryWrite() { state.withLock { $0.failing = true } }

  /// Holds every write until `release`.
  func hold() { state.withLock { $0.held = true } }

  func release() { state.withLock { $0.held = false } }

  /// A write is under way and held.
  var isWaiting: Bool { state.withLock { $0.waiting > 0 } }

  func onlyInICloud(_ identifier: String) { state.withLock { _ = $0.icloudOnly.insert(identifier) } }
}

/// A path the test sets; its watcher hears of each change, as the path monitor's does.
final class FakePath: NetworkWatch {
  let path = Mutex(PathSnapshot(satisfied: true, constrained: false, expensive: false))
  private let handler = Mutex<(@Sendable () -> Void)?>(nil)

  var current: PathSnapshot { path.withLock { $0 } }

  func onChange(_ handler: @escaping @Sendable () -> Void) { self.handler.withLock { $0 = handler } }

  func set(_ snapshot: PathSnapshot) {
    setUnheard(snapshot)
    handler.withLock { $0 }?()
  }

  /// A path the watcher is not told of: for a pass that is to send nothing, which the path coming back must not undo.
  func setUnheard(_ snapshot: PathSnapshot) { path.withLock { $0 = snapshot } }
}

/// Takes the uploads a pass hands over and records their start in the core, as the session does.
final class FakeUploader: Uploader {
  let ledger: any UploadLedger
  let sent = Mutex<[(key: ResourceKey, request: UploadRequest)]>([])
  private let handed = Mutex<[ResourceKey]>([])

  init(ledger: any UploadLedger) {
    self.ledger = ledger
  }

  func inFlight() async -> Set<ResourceKey> { Set(sent.withLock { $0.map(\.key) }) }

  /// Pause: the session's tasks end, and nobody tells the core.
  func cancelInFlight() async { forceQuit() }

  func enqueue(_ key: ResourceKey, request: UploadRequest, policy: NetworkPolicy) throws {
    try ledger.started(key)
    sent.withLock { $0.append((key, request)) }
    handed.withLock { $0.append(key) }
  }

  /// Every upload ever handed over, ended ones too.
  var everyKey: [ResourceKey] { handed.withLock { $0 } }

  /// The session is done with this upload.
  func finish(_ key: ResourceKey) { sent.withLock { $0.removeAll { $0.key == key } } }

  var keys: [ResourceKey] { sent.withLock { $0.map(\.key) } }

  /// The app was force-quit: the system cancelled the session's tasks and the new launch holds none.
  func forceQuit() { sent.withLock { $0.removeAll() } }
}

/// A count a part raises from any thread and a test reads.
final class Tally: Sendable {
  private let value = Mutex(0)

  var count: Int { value.withLock { $0 } }

  func add() { value.withLock { $0 += 1 } }
}

/// A switch a test flips and a part reads from any thread.
/// The delays a part asks for from any thread, in order.
final class Delays: Sendable {
  private let value = Mutex<[TimeInterval]>([])

  var all: [TimeInterval] { value.withLock { $0 } }

  func add(_ delay: TimeInterval) { value.withLock { $0.append(delay) } }
}

final class Flag: Sendable {
  private let value = Mutex(false)

  var isOn: Bool { value.withLock { $0 } }

  func set(_ on: Bool) { value.withLock { $0 = on } }
}

/// The core's stub (no server) in a folder of its own, removed when the rig goes.
final class StubCoreFolder {
  let core: Core
  let folder: URL

  /// With `server`, the core speaks HTTP to that address instead of to the stub.
  init(_ scenario: StubScenario = .full, server: String? = nil) throws {
    folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    let data = folder.appendingPathComponent("data").path
    let cache = folder.appendingPathComponent("cache").path
    if let server {
      core = try Core.open(
        config: CoreConfig(
          dataDir: data, cacheDir: cache, serverUrl: server, library: "family", deviceId: "test-device",
          credential: "op_revoked_key", cacheCapBytes: nil, serverPin: nil))
    } else {
      core = try Core.openStub(dataDir: data, cacheDir: cache, deviceId: "test-device", scenario: scenario)
    }
  }

  deinit {
    try? FileManager.default.removeItem(at: folder)
  }
}

/// A backup controller over a fake library, the core's stub and a defaults suite of its own.
@MainActor
final class BackupRig {
  let library: FakeLibrary
  let stub: StubCoreFolder
  // UserDefaults is thread-safe; only the cleanup in deinit reads it off the main actor.
  nonisolated(unsafe) let defaults: UserDefaults
  let history: ChangeHistory
  let writer = FakeWriter()
  let path = FakePath()
  let exporter: ResourceExporter
  let uploader: FakeUploader
  let lowPower = Flag()
  /// How many times the controller asked for a pass because the person chose what to back up.
  let starts = Tally()
  /// The waits the controller asked the system to wake the app after, for files the server is still processing.
  let refreshes = Delays()
  let describeQueue: DescribeQueue
  let controller: BackupController
  private let suite: String

  /// `recheckSleep` is what the controller waits with between looks at files the server is still processing.
  init(
    _ assets: [LibraryAsset] = [], access: LibraryAccess = .full, scenario: StubScenario = .full,
    recheckSleep: @escaping @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) },
    budgetBytes: Int64 = 1_000_000_000, batch: UInt32 = 50, server: String? = nil
  ) throws {
    library = FakeLibrary(assets, access: access)
    stub = try StubCoreFolder(scenario, server: server)
    (defaults, suite) = makeDefaults()
    history = ChangeHistory(history: library, folder: stub.folder.appendingPathComponent("data"))
    exporter = ResourceExporter(
      writer: writer, folder: stub.folder.appendingPathComponent("export"), budgetBytes: budgetBytes, batch: batch)
    uploader = FakeUploader(ledger: CoreLedger(backup: stub.core.backup()))
    describeQueue = DescribeQueue(folder: stub.folder.appendingPathComponent("data"))
    controller = BackupController(
      parts: BackupParts(
        backup: stub.core.backup(), scanner: LibraryScanner(reader: library), history: history, exporter: exporter,
        network: path, settings: DeviceSettings(defaults: defaults), uploader: uploader,
        describeQueue: describeQueue, scopeStore: ScopeStore(folder: stub.folder.appendingPathComponent("data")),
        device: DeviceFacts(name: "Test iPhone", osVersion: "18.0", appVersion: "0.1.0"),
        lowPower: { [lowPower] in lowPower.isOn }, start: { [starts] _ in starts.add() },
        pulseInterval: .milliseconds(40), recheckSleep: recheckSleep,
        scheduleRefresh: { [refreshes] delay in refreshes.add(delay) }))
  }

  deinit {
    defaults.removePersistentDomain(forName: suite)
  }

  var backup: Backup { stub.core.backup() }

  /// A pass that hands nothing to the uploader (an unusable path), so the plans stay queued.
  func runWithoutUploading() async {
    let before = path.current
    path.setUnheard(PathSnapshot(satisfied: false, constrained: false, expensive: false))
    await controller.run(.appOpen)
    path.setUnheard(before)
  }

  /// The uploads the core queued, whatever their back-off.
  func queued() throws -> [UploadPlan] {
    try backup.dueUploads(now: Int64.max, limit: 500)
  }

  /// What the core asks the shell to export now.
  func toExport() throws -> [LocalResource] {
    try backup.toExport(now: Int64(Date().timeIntervalSince1970), limit: 500)
  }

  /// Every resource the core holds on its way to the server: still to export, queued for upload, or (a Live
  /// Photo's clip, an edit) waiting for its original to be accepted.
  func listed() throws -> Set<ResourceKey> {
    let waiting = try toExport().map { ResourceKey(localRef: $0.localRef, kind: $0.kind) }
    let held = try backup.waiting(after: nil, limit: 500).items
      .map { ResourceKey(localRef: $0.localRef, kind: $0.kind) }
    return Set(waiting + held)
  }

  /// The server accepted this upload (a 201), as the session's answer would be recorded.
  func accept(_ key: ResourceKey) throws {
    _ = try CoreLedger(backup: backup).answered(
      key, status: 201, headers: [HttpHeader(name: "OP-Result", value: "accepted")], body: Data(), now: 1)
  }

  /// The server accepted this upload and named the photo (the answer's `OP-Image-Id`), as it does for every kept file.
  func acceptNamed(_ key: ResourceKey, imageId: String) throws {
    _ = try CoreLedger(backup: backup).answered(
      key, status: 201,
      headers: [HttpHeader(name: "OP-Result", value: "accepted"), HttpHeader(name: "OP-Image-Id", value: imageId)],
      body: Data(), now: 1)
  }
}
