import Foundation
@preconcurrency import OPPhoneCore
import Synchronization

@testable import Cropwright

/// A photo library in memory: its access, its assets and its albums.
final class FakeLibrary: LibraryReader {
  struct State {
    var access: LibraryAccess = .full
    var assets: [LibraryAsset] = []
    var albums: [String: Set<String>] = [:]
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
    assets(in: scope).filter { identifiers.contains($0.identifier) }
  }

  func allIdentifiers() -> [String] { state.withLock { $0.assets.map(\.identifier) } }

  func add(_ asset: LibraryAsset) { state.withLock { $0.assets.append(asset) } }

  func remove(_ identifier: String) { state.withLock { $0.assets.removeAll { $0.identifier == identifier } } }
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

/// The core's stub (no server) in a folder of its own, removed when the rig goes.
final class StubCoreFolder {
  let core: Core
  let folder: URL

  init(_ scenario: StubScenario = .full) throws {
    folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    core = try Core.openStub(
      dataDir: folder.appendingPathComponent("data").path, cacheDir: folder.appendingPathComponent("cache").path,
      deviceId: "test-device", scenario: scenario)
  }

  deinit {
    try? FileManager.default.removeItem(at: folder)
  }
}

/// A backup controller over a fake library and the core's stub.
@MainActor
final class BackupRig {
  let library: FakeLibrary
  let stub: StubCoreFolder
  let controller: BackupController

  init(_ assets: [LibraryAsset] = [], access: LibraryAccess = .full, scenario: StubScenario = .full) throws {
    library = FakeLibrary(assets, access: access)
    stub = try StubCoreFolder(scenario)
    controller = BackupController(
      parts: BackupParts(backup: stub.core.backup(), scanner: LibraryScanner(reader: library)))
  }

  var backup: Backup { stub.core.backup() }

  /// What the core asks the shell to export now.
  func toExport() throws -> [LocalResource] {
    try backup.toExport(now: Int64(Date().timeIntervalSince1970), limit: 500)
  }
}
