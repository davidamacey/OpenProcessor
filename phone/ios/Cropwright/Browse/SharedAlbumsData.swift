import OPPhoneCore
import UIKit

/// What the shared-albums screens read from the phone's copy: the core's `SharedAlbums`, or a stand-in in a
/// test. Albums other people share with the person are read-only, so there is nothing here that writes.
protocol SharedReading: Sendable {
  func albumsPage(after: String?, limit: UInt32) throws -> SharedAlbumPage
  func album(shareId: String, albumId: String) throws -> SharedAlbum?
  func albumPage(shareId: String, albumId: String, after: String?, limit: UInt32) throws -> SharedPhotoPage
}

extension SharedAlbums: SharedReading {}

/// Where a shared photo's thumbnail and preview come from: the core, through the share's own route.
protocol SharedPictureSource: Sendable {
  func picture(shareId: String, imageId: String, kind: PictureKind, cancel: CancelToken) async throws -> String
}

extension SharedAlbums: SharedPictureSource {}

/// Both of the core's shared-album objects in one, so a hub takes one stand-in in a test.
protocol SharedSource: SharedReading, SharedPictureSource {}

extension SharedAlbums: SharedSource {}

/// Every shared album, and every photo of one, read a page at a time until the cursor ends.
enum SharedLists {
  static let pageSize: UInt32 = 500

  static func albums(_ reader: SharedReading) throws -> [SharedAlbum] {
    var found: [SharedAlbum] = []
    var after: String?
    repeat {
      let page = try reader.albumsPage(after: after, limit: pageSize)
      found += page.albums
      after = page.next
    } while after != nil
    return found
  }

  static func photos(_ reader: SharedReading, of album: SharedAlbum) throws -> [SharedPhoto] {
    var found: [SharedPhoto] = []
    var after: String?
    repeat {
      let page = try reader.albumPage(shareId: album.shareId, albumId: album.albumId, after: after, limit: pageSize)
      found += page.photos
      after = page.next
    } while after != nil
    return found
  }
}

/// What a shared picture request came to.
enum SharedPictureOutcome: Sendable {
  case image(UIImage)
  /// The sentence to show: the core's or the server's own (a photo the owner withdrew is refused with it).
  case failed(String)
}

/// Thumbnails and previews of shared photos: from memory, else through the core's cache. Only a few are
/// fetched at once. The memory is the browse screens' own `PictureMemory`.
actor SharedImageLoader {
  nonisolated let memory = PictureMemory(limit: 400)
  private let pictures: SharedPictureSource
  private let gate = LoadGate(limit: 6)

  init(pictures: SharedPictureSource) { self.pictures = pictures }

  nonisolated static func key(_ imageId: String, _ kind: PictureKind) -> String {
    ImageLoader.key(imageId, kind)
  }

  nonisolated func cached(_ imageId: String, _ kind: PictureKind) -> UIImage? {
    memory.image(Self.key(imageId, kind))
  }

  func image(shareId: String, imageId: String, kind: PictureKind) async -> SharedPictureOutcome {
    let key = Self.key(imageId, kind)
    if let hit = memory.image(key) { return .image(hit) }
    await gate.enter()
    let outcome = await load(shareId: shareId, imageId: imageId, kind: kind, key: key)
    await gate.leave()
    return outcome
  }

  /// Drop what is held for photos a share no longer holds.
  func forget(_ imageIds: [String]) {
    for imageId in imageIds {
      memory.remove(Self.key(imageId, .thumbnail))
      memory.remove(Self.key(imageId, .preview))
    }
  }

  private func load(shareId: String, imageId: String, kind: PictureKind, key: String) async -> SharedPictureOutcome {
    let token = CancelToken()
    do {
      let path = try await withTaskCancellationHandler {
        try await pictures.picture(shareId: shareId, imageId: imageId, kind: kind, cancel: token)
      } onCancel: {
        token.cancel()
      }
      let unreadable = SharedPictureOutcome.failed(String(localized: "This picture could not be read."))
      guard let decoded = UIImage(contentsOfFile: path) else { return unreadable }
      guard let ready = await decoded.byPreparingForDisplay() else { return unreadable }
      memory.store(ready, for: key)
      return .image(ready)
    } catch {
      return .failed(await BrowseWords.sentence(for: error))
    }
  }
}
