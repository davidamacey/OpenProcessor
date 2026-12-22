import Foundation
@preconcurrency import OPPhoneCore
import Observation

/// The albums the person chose to keep on this iPhone: nothing in them is ever offered for deletion.
struct KeepAlbumStore {
  static let key = "keep_albums"

  let defaults: UserDefaults

  var albums: Set<String> { Set(defaults.stringArray(forKey: Self.key) ?? []) }

  func save(_ albums: Set<String>) {
    defaults.set(albums.sorted(), forKey: Self.key)
  }
}

/// What freeing up space has done so far on this iPhone, kept across launches for the status card.
struct SpaceLog {
  static let countKey = "freed_count"
  static let bytesKey = "freed_bytes"

  let defaults: UserDefaults

  var count: Int { defaults.integer(forKey: Self.countKey) }
  var bytes: UInt64 { UInt64(max(0, defaults.integer(forKey: Self.bytesKey))) }

  func record(count: Int, bytes: UInt64) {
    defaults.set(self.count + count, forKey: Self.countKey)
    defaults.set(Int(self.bytes + bytes), forKey: Self.bytesKey)
  }

  static func forget(in defaults: UserDefaults) {
    for key in [countKey, bytesKey] { defaults.removeObject(forKey: key) }
  }
}

/// What the screen says about an offer of space: counts and sizes come from the core's proof.
struct SpaceOffer: Equatable, Sendable {
  /// The assets that may go, by reference, oldest first, with their bytes on the phone.
  let refs: [String]
  let sizes: [String: UInt64]
  var bytes: UInt64 { sizes.values.reduce(0, +) }
  func bytes(of refs: [String]) -> UInt64 { refs.reduce(0) { $0 + (sizes[$1] ?? 0) } }
  /// Assets kept back because they are in a keep-on-phone album.
  let keptByAlbum: Int
}

/// What the space and delete-sync controllers work with, so a test or stub mode swaps one part.
struct SpaceParts {
  let backup: Backup
  let scanner: LibraryScanner
  let deleter: any LibraryDeleter
  let settings: DeviceSettings
  /// Holds a step so its loading state can be looked at (stub mode).
  var pause: @Sendable () async -> Void = {}
  var clock: @Sendable () -> Date = { Date() }
}

/// Free up space: the backed-up photos older than the setting and outside the keep albums, each proved by the
/// server byte for byte right before it is offered and again right before it is deleted, in batches the person
/// confirmed. An offer stands only while the person looks at it: it is dropped when they come back to the app.
/// The core decides what may be offered (`Backup.freeUpCandidates`, `verifyForDeletion`); this class pages through
/// its answers, asks PhotoKit to delete and tells the core what went.
@MainActor
@Observable
final class SpaceController {
  enum State: Equatable {
    case idle
    /// The setting is Never: nothing is offered and nobody is asked.
    case off
    /// Asking the server; `checked` photos so far.
    case checking(checked: Int)
    /// Nothing can be freed now.
    case nothing(notProven: Int)
    case ready(SpaceOffer)
    case deleting
    /// `notProven` photos of the offer stayed: edited since, or no longer proved by the server.
    case done(deleted: Int, bytes: UInt64, declined: Bool, notProven: Int)
    case failed(String)
  }

  private(set) var state: State = .idle
  private(set) var albums: [LibraryAlbum] = []

  private let backup: Backup
  private let scanner: LibraryScanner
  private let phone: PhoneDeleter
  private let settings: DeviceSettings
  private let pause: @Sendable () async -> Void
  private let clock: @Sendable () -> Date
  /// The token of the check under way; the state is that check's to write.
  private var cancel = CancelToken()

  init(parts: SpaceParts) {
    backup = parts.backup
    scanner = parts.scanner
    phone = PhoneDeleter(backup: parts.backup, scanner: parts.scanner, deleter: parts.deleter)
    settings = parts.settings
    pause = parts.pause
    clock = parts.clock
  }

  var keep: KeepAlbumStore { KeepAlbumStore(defaults: settings.defaults) }
  var log: SpaceLog { SpaceLog(defaults: settings.defaults) }
  var days: Int { settings.freeUpDays }

  func loadAlbums() async {
    albums = await scanner.albums()
  }

  func chooseKept(_ albums: Set<String>) {
    keep.save(albums)
    stop()
    state = .idle
  }

  func stop() {
    cancel.cancel()
  }

  /// The person came back to the app: in between a photo may have been edited or deleted, so the offer goes and is
  /// made again from the library as it is now. The system's own question sends the app to the background and back
  /// too, so a deletion under way goes on.
  func becameActive() async {
    guard case .ready = state else { return }
    state = .idle
    await check()
  }

  /// Counts what can go: pages of the core's candidates, minus the keep albums, each page proved by the
  /// server before it is counted. Nothing is deleted here.
  func check() async {
    guard state != .deleting else { return }
    stop()
    guard days != DeviceSettings.freeUpNever else {
      state = .off
      return
    }
    let mine = CancelToken()
    cancel = mine
    state = .checking(checked: 0)
    await pause()
    let found: State
    do {
      found = try await look(mine)
    } catch PhoneError.Cancelled {
      found = .idle
    } catch {
      found = .failed(AppModel.sentence(for: error))
    }
    if cancel === mine { state = found }
  }

  private func look(_ mine: CancelToken) async throws -> State {
    let keptRefs = await keepRefs()
    let identifiers = await scanner.allReferences()
    let cutoff = LibraryScanner.milliseconds(clock().addingTimeInterval(-Double(days) * 86_400))
    var refs: [String] = []
    var sizes: [String: UInt64] = [:]
    var keptByAlbum = 0
    var notProven = 0
    var checked = 0
    var after: String?
    repeat {
      let page = try backup.freeUpCandidates(createdBeforeMs: cutoff, after: after, limit: UInt32(PhoneDeleter.batch))
      let free = page.items.map(\.localRef).filter { !keptRefs.contains($0) }
      keptByAlbum += page.items.count - free.count
      // What the person deleted since the last pass is neither offered nor counted as not proved.
      let wanted = free.filter { identifiers[$0] != nil }
      if !wanted.isEmpty {
        let listing = await scanner.scan(Set(wanted.compactMap { identifiers[$0] }), in: .everything)
        let verdict = try await backup.verifyForDeletion(localRefs: wanted, current: listing.resources, cancel: mine)
        refs += verdict.offered.map(\.localRef)
        for asset in verdict.offered { sizes[asset.localRef] = asset.sizeBytes }
        notProven += Int(verdict.refused)
      }
      if mine.isCancelled() { throw PhoneError.Cancelled }
      checked += page.items.count
      state = .checking(checked: checked)
      after = page.next
    } while after != nil
    return refs.isEmpty
      ? .nothing(notProven: notProven) : .ready(SpaceOffer(refs: refs, sizes: sizes, keptByAlbum: keptByAlbum))
  }

  /// Deletes the offer from the phone, one system call per batch of 500, each batch proved once more first; the
  /// system asks the person to confirm each call. What went is forgotten by the core and added to the log batch by
  /// batch.
  func deleteOffered() async {
    guard case .ready(let offer) = state else { return }
    state = .deleting
    do {
      let result = try await phone.delete(offer.refs, proving: true) { batch in
        if !batch.gone.isEmpty { _ = try backup.forget(localRefs: batch.gone) }
        if !batch.deleted.isEmpty { log.record(count: batch.deleted.count, bytes: offer.bytes(of: batch.deleted)) }
      }
      let (deleted, notProven) = (result.deleted.count, result.unproven.count)
      state =
        deleted == 0 && notProven > 0 && !result.declined
        ? .nothing(notProven: notProven)
        : .done(
          deleted: deleted, bytes: offer.bytes(of: result.deleted), declined: result.declined, notProven: notProven)
    } catch {
      state = .failed(AppModel.sentence(for: error))
    }
  }

  /// The references of the assets in the keep albums.
  private func keepRefs() async -> Set<String> {
    let chosen = keep.albums
    guard !chosen.isEmpty else { return [] }
    let listing = await scanner.scan(.albums(chosen))
    return Set(listing.identifiers.keys)
  }
}
