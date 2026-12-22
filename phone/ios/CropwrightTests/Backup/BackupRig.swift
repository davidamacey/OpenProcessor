import Foundation
@preconcurrency import OPPhoneCore

@testable import Cropwright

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
    budgetBytes: Int64 = 1_000_000_000, batch: UInt32 = 50, server: String? = nil,
    leaveBound: Duration = .seconds(30)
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
        scheduleRefresh: { [refreshes] delay in refreshes.add(delay) }, leaveBound: leaveBound))
  }

  /// The server takes every file in flight and the session says so.
  func acceptAll() throws {
    for key in uploader.keys {
      try acceptNamed(key, imageId: "img-" + key.localRef)
      exporter.remove(key)
      uploader.finish(key)
      controller.uploadEnded(key, .accepted)
    }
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
  func accept(_ key: ResourceKey) throws { try answer(key, .accepted()) }

  /// The server accepted this upload and named the photo (the answer's `OP-Image-Id`), as it does for every kept file.
  func acceptNamed(_ key: ResourceKey, imageId: String) throws {
    try answer(key, .accepted(as: imageId))
  }

  /// The server answered the upload of the file the core planned for this resource.
  func answer(_ key: ResourceKey, _ reply: ServerReply, now: Int64 = 1) throws {
    _ = try CoreLedger(backup: backup).answered(sent(key), reply: reply, now: now)
  }

  /// The file handed over for this resource, or the queued one when nothing was handed over.
  func sent(_ key: ResourceKey) throws -> SentFile {
    let queued = try queued().first { $0.localRef == key.localRef && $0.kind == key.kind }?.sha256
    return SentFile(key: key, sha256: uploader.sha256(of: key) ?? queued ?? "")
  }
}

extension ServerReply {
  /// A 201 for a kept file, with the photo's name when the server gave one.
  static func accepted(as imageId: String? = nil) -> ServerReply {
    let named = imageId.map { [HttpHeader(name: "OP-Image-Id", value: $0)] } ?? []
    return ServerReply(
      status: 201, headers: [HttpHeader(name: "OP-Result", value: "accepted")] + named, body: Data())
  }
}
