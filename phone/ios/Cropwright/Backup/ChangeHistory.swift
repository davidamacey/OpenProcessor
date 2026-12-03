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
/// reads for what the core already knows).
struct ChangeHistory {
  enum Read: Equatable {
    /// List the whole scope; save `token` (taken before the scan) once the core has the listing.
    case fullScan(token: Data?)
    case changes(LibraryChanges)
  }

  let history: any LibraryHistory
  let defaults: UserDefaults
  let key: String

  init(history: any LibraryHistory, defaults: UserDefaults, library: String) {
    self.history = history
    self.defaults = defaults
    key = "backup_change_token_" + library
  }

  func read() -> Read {
    guard let saved = defaults.data(forKey: key) else { return .fullScan(token: try? history.currentToken()) }
    do {
      return .changes(try history.changes(since: saved))
    } catch {
      return .fullScan(token: try? history.currentToken())
    }
  }

  /// A full scan whatever is saved (the scope changed, or the system's processing task asked for one).
  func readAll() -> Read {
    .fullScan(token: try? history.currentToken())
  }

  func save(_ token: Data?) {
    defaults.set(token, forKey: key)
  }

  func forget() {
    defaults.removeObject(forKey: key)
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
