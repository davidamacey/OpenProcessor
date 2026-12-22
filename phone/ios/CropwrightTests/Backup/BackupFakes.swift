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
    /// While set, a listing of the scope waits before it answers.
    var listingHeld = false
    var listing = false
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
    state.withLock {
      $0.scopeReads += 1
      $0.listing = true
    }
    // PhotoKit's fetch is synchronous and takes no cancel; the bound frees the thread if a test forgets to release.
    let end = Date().addingTimeInterval(20)
    while state.withLock({ $0.listingHeld }) && Date() < end { Thread.sleep(forTimeInterval: 0.01) }
    return members(of: scope)
  }

  /// Holds every listing of the scope until `releaseListing`.
  func holdListing() { state.withLock { $0.listingHeld = true } }

  func releaseListing() { state.withLock { $0.listingHeld = false } }

  /// A listing was asked for.
  var isListing: Bool { state.withLock { $0.listing } }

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

  /// The person edited an asset: it is modified later and logged in the history.
  func edit(_ identifier: String) {
    state.withLock { state in
      guard let index = state.assets.firstIndex(where: { $0.identifier == identifier }) else { return }
      let old = state.assets[index]
      state.assets[index] = LibraryAsset(
        identifier: identifier, created: old.created, modified: old.modified?.addingTimeInterval(60), kinds: old.kinds)
      state.version += 1
      state.log.append(Change(version: state.version, changed: [identifier]))
    }
  }

  /// Adds an asset the history says nothing of, as one that was always there and that an older version did not list.
  func addUnlogged(_ asset: LibraryAsset) { state.withLock { $0.assets.append(asset) } }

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
    /// Whether a held write ends when its task is cancelled; `PHAssetResourceManager.writeData` does not.
    var cancellable = true
    var waiting = 0
  }

  let state = Mutex(State())

  func write(_ kind: ResourceKind, of identifier: String, to file: URL, network: Bool) async throws {
    state.withLock { $0.waiting += 1 }
    defer { state.withLock { $0.waiting -= 1 } }
    while state.withLock({ $0.held }) {
      if state.withLock({ $0.cancellable }) {
        try await Task.sleep(for: .milliseconds(10))
      } else {
        await withCheckedContinuation { done in
          DispatchQueue.global().asyncAfter(deadline: .now() + .milliseconds(10)) { done.resume() }
        }
      }
    }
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
  func hold(cancellable: Bool = true) {
    state.withLock {
      $0.held = true
      $0.cancellable = cancellable
    }
  }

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
  private let cancelHeld = Mutex(false)
  private let meanwhile = Mutex<(@MainActor @Sendable () -> Void)?>(nil)
  private let refused = Mutex<[ResourceKind]>([])

  init(ledger: any UploadLedger) {
    self.ledger = ledger
  }

  func inFlight() async -> Set<ResourceKey> {
    let held = Set(sent.withLock { $0.map(\.key) })
    let meanwhile = meanwhile.withLock { act in
      defer { act = nil }
      return act
    }
    await meanwhile?()
    return held
  }

  /// What happens once between the session's look at its tasks and its answer.
  func answerInFlightAfter(_ act: @escaping @MainActor @Sendable () -> Void) { meanwhile.withLock { $0 = act } }

  /// Pause: the session's tasks end, and nobody tells the core.
  func cancelInFlight() async {
    while cancelHeld.withLock({ $0 }) { try? await Task.sleep(for: .milliseconds(10)) }
    forceQuit()
  }

  /// A session that does not answer until `releaseCancel`.
  func holdCancel() { cancelHeld.withLock { $0 = true } }

  func releaseCancel() { cancelHeld.withLock { $0 = false } }

  /// Files of this kind cannot be handed over from now on.
  func refuse(_ kind: ResourceKind) { refused.withLock { $0.append(kind) } }

  func enqueue(_ key: ResourceKey, request: UploadRequest, policy: NetworkPolicy) throws {
    if refused.withLock({ $0.contains(key.kind) }) { throw ExportFailure.failed }
    try ledger.started(key)
    sent.withLock { $0.append((key, request)) }
    handed.withLock { $0.append(key) }
  }

  /// Every upload ever handed over, ended ones too.
  var everyKey: [ResourceKey] { handed.withLock { $0 } }

  /// The SHA-256 the request of this upload was made for.
  func sha256(of key: ResourceKey) -> String? { sent.withLock { $0.last { $0.key == key }?.request.sha256 } }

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
