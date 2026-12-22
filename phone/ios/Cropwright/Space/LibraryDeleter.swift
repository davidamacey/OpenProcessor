import Foundation
@preconcurrency import OPPhoneCore
import Photos
import Synchronization

/// The person declined the system's own deletion question.
struct DeletionDeclined: Error, Equatable {}

/// Deletes assets from the photo library: PhotoKit in the app, a stand-in in the tests and in stub mode.
/// The system asks the person to confirm every call before anything is deleted.
protocol LibraryDeleter: Sendable {
  /// Deletes the assets named by these identifiers and answers the identifiers that are gone afterwards.
  /// Throws `DeletionDeclined` when the person says no to the system's question.
  func delete(_ identifiers: [String]) async throws -> Set<String>
}

/// PhotoKit's deletion. `PHAssetChangeRequest.deleteAssets(_:)` runs inside `performChanges`, which makes the
/// system show its own confirmation (the app cannot skip it); the assets go to Recently Deleted for 30 days
/// and, with iCloud Photos on, leave the person's other devices too. Only assets of the person's own library
/// are named: a shared-album or synced asset is never passed, so a call deletes nothing it did not name.
/// https://developer.apple.com/documentation/photos/phassetchangerequest/deleteassets(_:)
struct PhotoKitDeleter: LibraryDeleter {
  func delete(_ identifiers: [String]) async throws -> Set<String> {
    let named = Self.ownAssets(identifiers)
    guard !named.identifiers.isEmpty else { return [] }
    do {
      try await PHPhotoLibrary.shared().performChanges {
        PHAssetChangeRequest.deleteAssets(named.assets)
      }
    } catch let error as PHPhotosError where error.code == .userCancelled {
      throw DeletionDeclined()
    }
    return named.identifiers.subtracting(Self.stillThere(named.identifiers))
  }

  /// The assets of the person's own library among the identifiers, as the array PhotoKit takes.
  private static func ownAssets(_ identifiers: [String]) -> OwnAssets {
    var found: [PHAsset] = []
    PHAsset.fetchAssets(withLocalIdentifiers: identifiers, options: nil).enumerateObjects { asset, _, _ in
      if asset.sourceType == .typeUserLibrary { found.append(asset) }
    }
    return OwnAssets(assets: found as NSArray, identifiers: Set(found.map(\.localIdentifier)))
  }

  private static func stillThere(_ identifiers: Set<String>) -> Set<String> {
    var left = Set<String>()
    PHAsset.fetchAssets(withLocalIdentifiers: Array(identifiers), options: nil).enumerateObjects { asset, _, _ in
      left.insert(asset.localIdentifier)
    }
    return left
  }
}

/// The assets handed to `performChanges`, whose block is `@Sendable`; PhotoKit reads them on its own queue.
private struct OwnAssets: @unchecked Sendable {
  let assets: NSArray
  let identifiers: Set<String>
}

/// What a deletion from the phone did, by asset reference.
struct PhoneDeletion: Equatable, Sendable {
  /// Gone from the phone now.
  var deleted: [String] = []
  /// Not on the phone any more (deleted by the person already, or hidden from the app).
  var missing: [String] = []
  /// Named but still there: not in the person's own library, or the system did not delete it.
  var kept: [String] = []
  /// Not named to the system: edited since it was offered, or the server no longer proves that it holds it.
  var unproven: [String] = []
  /// The person said no to the system's question; the batches after it were not asked.
  var declined = false

  var gone: [String] { deleted + missing }

  mutating func add(_ batch: PhoneDeletion) {
    deleted += batch.deleted
    missing += batch.missing
    kept += batch.kept
    unproven += batch.unproven
    declined = declined || batch.declined
  }
}

/// Deletes assets of the phone by their references, a batch of at most `batch` per system call.
struct PhoneDeleter: Sendable {
  /// The most assets one deletion call names (one batch of the free-up list).
  static let batch = 500

  private struct Named {
    let ref: String
    let identifier: String
  }

  let backup: Backup
  let scanner: LibraryScanner
  let deleter: any LibraryDeleter

  /// With `proving`, each batch is proved by the server again right before the system is asked for it, and what was
  /// edited since stays. `recorded` hears what each batch did before the next one is asked for: a later batch can
  /// fail and the app can be killed at any time, and a photo that is gone but not recorded would be taken for one
  /// the person deleted. The core keeps the batch the system is asked for (`startFreeing`), so that holds too for an
  /// app that is killed before `recorded` is called; the next deletion settles what such an app left.
  func delete(_ refs: [String], proving: Bool, recorded: @MainActor (PhoneDeletion) throws -> Void) async throws
    -> PhoneDeletion
  {
    let identifiers = await scanner.allReferences()
    try backup.settleFreeing(stillHere: backup.freeing().filter { identifiers[$0] != nil })
    var outcome = PhoneDeletion()
    var named: [Named] = []
    for ref in refs {
      if let identifier = identifiers[ref] {
        named.append(Named(ref: ref, identifier: identifier))
      } else {
        outcome.missing.append(ref)
      }
    }
    if !outcome.missing.isEmpty { try await recorded(outcome) }
    for start in stride(from: 0, to: named.count, by: Self.batch) {
      let done = try await deleteBatch(Array(named[start..<min(start + Self.batch, named.count)]), proving: proving)
      try await recorded(done)
      outcome.add(done)
      if done.declined {
        outcome.kept += named.dropFirst(start + Self.batch).map(\.ref)
        break
      }
    }
    try backup.settleFreeing(stillHere: outcome.kept)
    return outcome
  }

  private func deleteBatch(_ batch: [Named], proving: Bool) async throws -> PhoneDeletion {
    var done = PhoneDeletion()
    let going = try await proving ? stillProved(batch) : batch
    let goingRefs = Set(going.map(\.ref))
    done.unproven = batch.map(\.ref).filter { !goingRefs.contains($0) }
    guard !going.isEmpty else { return done }
    try backup.startFreeing(localRefs: going.map(\.ref))
    do {
      let gone = try await deleter.delete(going.map(\.identifier))
      for item in going {
        if gone.contains(item.identifier) { done.deleted.append(item.ref) } else { done.kept.append(item.ref) }
      }
    } catch is DeletionDeclined {
      done.declined = true
      done.kept = going.map(\.ref)
    }
    return done
  }

  /// The assets of the batch that the server proves now and that the library lists the same before and after it was
  /// asked. The core compares the listing before with what it hashed; an edit made during the question shows after it.
  private func stillProved(_ batch: [Named]) async throws -> [Named] {
    let identifiers = Set(batch.map(\.identifier))
    let before = await scanner.scan(identifiers, in: .everything).resources
    let verdict = try await backup.verifyForDeletion(
      localRefs: batch.map(\.ref), current: before, cancel: CancelToken())
    let after = await scanner.scan(identifiers, in: .everything).resources
    let (was, isNow) = (Self.byAsset(before), Self.byAsset(after))
    let proved = Set(verdict.offered.map(\.localRef))
    return batch.filter { proved.contains($0.ref) && was[$0.ref] == isNow[$0.ref] }
  }

  private static func byAsset(_ resources: [LocalResource]) -> [String: Set<LocalResource>] {
    Dictionary(grouping: resources, by: \.localRef).mapValues(Set.init)
  }
}

/// The identifiers the stub's deleter removed, shared by the stub library's listings and its deleter.
final class StubRemovals: Sendable {
  private let identifiers = Mutex<Set<String>>([])

  func add(_ more: [String]) { identifiers.withLock { $0.formUnion(more) } }

  func contains(_ identifier: String) -> Bool { identifiers.withLock { $0.contains(identifier) } }
}

/// Stub mode deletes at once, with no system question: the listings then leave the assets out.
extension StubLibrary: LibraryDeleter {
  func delete(_ identifiers: [String]) async throws -> Set<String> {
    removed.add(identifiers)
    return Set(identifiers)
  }
}

/// Stub mode's person who says no to the system's question (`-stub-space declined`).
struct DecliningDeleter: LibraryDeleter {
  func delete(_ identifiers: [String]) async throws -> Set<String> { throw DeletionDeclined() }
}

extension PhotoKitLibrary: LibraryDeleter {
  func delete(_ identifiers: [String]) async throws -> Set<String> {
    try await PhotoKitDeleter().delete(identifiers)
  }
}
