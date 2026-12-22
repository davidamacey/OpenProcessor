import Foundation
import Photos

/// What changed in the library since a saved token, and the token that covers these changes.
struct LibraryChanges: Equatable, Sendable {
  /// Inserted or updated assets.
  var changed: Set<String> = []
  var deleted: Set<String> = []
  /// An album was added, changed or removed (its members may have changed).
  var albumsChanged = false
  var token: Data
}

enum ChangeHistoryFailure: Error, Equatable {
  /// The library's history no longer reaches the saved token.
  case expired
  /// The saved token cannot be read back.
  case unreadable
}

/// The library's persistent change history: PhotoKit in the app, a fake in the tests.
/// https://developer.apple.com/documentation/photos/phphotolibrary/fetchpersistentchanges(since:)
protocol LibraryHistory: Sendable {
  /// The library's current token, archived.
  func currentToken() throws -> Data
  /// The changes since `token`; `ChangeHistoryFailure.expired` when the history no longer reaches it.
  func changes(since token: Data) throws -> LibraryChanges
}

/// The last token this library's backup read up to, and what a pass reads next: the changes since it,
/// or the whole scope when there is no token or the history cannot reach it (a full scan costs no file
/// reads for what the core already knows). A token saved under other listing rules
/// (`PhotoKitLibrary.listingRules`) counts as none. The token is a file beside the core's store, so the two
/// are made and removed together: a new store always starts with a full scan.
struct ChangeHistory {
  enum Read: Equatable {
    /// List the whole scope; save `token` (taken before the scan) once the core has the listing.
    case fullScan(token: Data?)
    case changes(LibraryChanges)
  }

  /// What the file holds. The file of 0.7.0 is the bare token, which does not read as this.
  private struct Saved: Codable {
    let listingRules: Int
    let token: Data
  }

  let history: any LibraryHistory
  let file: URL

  /// `folder` is the library's data folder, where the core keeps its store.
  init(history: any LibraryHistory, folder: URL) {
    self.history = history
    file = folder.appendingPathComponent("photo_change_token", isDirectory: false)
  }

  func read() -> Read {
    guard let data = try? Data(contentsOf: file),
      let saved = try? PropertyListDecoder().decode(Saved.self, from: data),
      saved.listingRules == PhotoKitLibrary.listingRules,
      let changes = try? history.changes(since: saved.token)
    else { return readAll() }
    return .changes(changes)
  }

  /// A full scan whatever is saved.
  func readAll() -> Read {
    .fullScan(token: try? history.currentToken())
  }

  func save(_ token: Data?) {
    guard let token,
      let data = try? PropertyListEncoder().encode(Saved(listingRules: PhotoKitLibrary.listingRules, token: token))
    else { return forget() }
    try? data.write(to: file, options: [.atomic])
  }

  func forget() {
    try? FileManager.default.removeItem(at: file)
  }
}

extension PhotoKitLibrary: LibraryHistory {
  func currentToken() throws -> Data {
    try Self.archive(PHPhotoLibrary.shared().currentChangeToken)
  }

  func changes(since saved: Data) throws -> LibraryChanges {
    guard let token = try NSKeyedUnarchiver.unarchivedObject(ofClass: PHPersistentChangeToken.self, from: saved)
    else { throw ChangeHistoryFailure.unreadable }
    var result = LibraryChanges(token: saved)
    do {
      for change in try PHPhotoLibrary.shared().fetchPersistentChanges(since: token) {
        let assets = try change.changeDetails(for: .asset)
        let present = assets.insertedLocalIdentifiers.union(assets.updatedLocalIdentifiers)
        result.changed.subtract(assets.deletedLocalIdentifiers)
        result.deleted.formUnion(assets.deletedLocalIdentifiers)
        result.deleted.subtract(present)
        result.changed.formUnion(present)
        let albums = try change.changeDetails(for: .assetCollection)
        if !albums.insertedLocalIdentifiers.isEmpty || !albums.updatedLocalIdentifiers.isEmpty
          || !albums.deletedLocalIdentifiers.isEmpty
        {
          result.albumsChanged = true
        }
        result.token = try Self.archive(change.changeToken)
      }
    } catch let error as PHPhotosError where error.code == .persistentChangeTokenExpired {
      throw ChangeHistoryFailure.expired
    }
    return result
  }

  /// `PHPersistentChangeToken` supports secure coding, so it is kept as archived data.
  static func archive(_ token: PHPersistentChangeToken) throws -> Data {
    try NSKeyedArchiver.archivedData(withRootObject: token, requiringSecureCoding: true)
  }
}

/// Stub mode's library never changes: every pass after the first reads no change.
extension StubLibrary: LibraryHistory {
  func currentToken() throws -> Data { Data("stub".utf8) }

  func changes(since token: Data) throws -> LibraryChanges { LibraryChanges(token: token) }
}
