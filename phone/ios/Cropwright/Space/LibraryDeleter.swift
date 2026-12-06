import Foundation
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
  /// The person said no to the system's question; the batches after it were not asked.
  var declined = false
}

/// Deletes assets of the phone by their references, a batch of at most `batch` per system call.
struct PhoneDeleter: Sendable {
  /// The most assets one deletion call names (one batch of the free-up list).
  static let batch = 500

  let scanner: LibraryScanner
  let deleter: any LibraryDeleter

  func delete(_ refs: [String]) async throws -> PhoneDeletion {
    let identifiers = await scanner.allReferences()
    var outcome = PhoneDeletion()
    var named: [(ref: String, identifier: String)] = []
    for ref in refs {
      if let identifier = identifiers[ref] { named.append((ref, identifier)) } else { outcome.missing.append(ref) }
    }
    for start in stride(from: 0, to: named.count, by: Self.batch) {
      let chunk = Array(named[start..<min(start + Self.batch, named.count)])
      do {
        let gone = try await deleter.delete(chunk.map { $0.identifier })
        for item in chunk {
          if gone.contains(item.identifier) { outcome.deleted.append(item.ref) } else { outcome.kept.append(item.ref) }
        }
      } catch is DeletionDeclined {
        outcome.declined = true
        outcome.kept += named[start...].map { $0.ref }
        return outcome
      }
    }
    return outcome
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
