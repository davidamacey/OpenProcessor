import OPPhoneCore
import Synchronization
import UIKit

/// Stub mode with `-stub-tiles <n>`: a library of `n` photos made in memory, 250 to a month, so the grid can
/// be scrolled through thousands of tiles without a server. Not the core's data: only for the scroll check.
struct SyntheticLibrary: LibraryReading {
  static let perMonth = 250
  let photoCount: Int

  private func month(ofBlock block: Int) -> String {
    let index = 2026 * 12 + 11 - block
    return String(format: "%04d-%02d", index / 12, index % 12 + 1)
  }

  private func blockIndex(ofMonth month: String) -> Int? {
    let parts = month.split(separator: "-").compactMap { Int($0) }
    guard parts.count == 2 else { return nil }
    return 2026 * 12 + 11 - (parts[0] * 12 + parts[1] - 1)
  }

  private func make(_ index: Int) -> Photo {
    Photo(
      imageId: String(format: "synthetic-%06d", index), aspect: 1, thumbhash: nil,
      takenLocal: month(ofBlock: index / Self.perMonth) + "-15T12:00:00", takenUtc: nil, favourite: false,
      inTimeline: true, media: .photo, durationS: nil, stackId: nil, stackPick: nil, badges: [],
      alt: "Photo \(index + 1)", updated: "", hdrKind: nil, contentEtag: nil)
  }

  func months() throws -> [MonthCount] {
    let blocks = (photoCount + Self.perMonth - 1) / Self.perMonth
    return (0..<blocks).map { block in
      let count = min(Self.perMonth, photoCount - block * Self.perMonth)
      return MonthCount(month: month(ofBlock: block), count: UInt64(count))
    }
  }

  func timelinePage(month: String, after: String?, limit: UInt32) throws -> PhotoPage {
    guard let block = blockIndex(ofMonth: month) else { return PhotoPage(photos: [], next: nil) }
    let first = block * Self.perMonth
    let end = min(photoCount, first + Self.perMonth)
    let start = after.flatMap { Int($0) }.map { $0 + 1 } ?? first
    let stop = min(end, start + Int(limit))
    let photos = start < stop ? (start..<stop).map(make) : []
    return PhotoPage(photos: photos, next: stop < end ? String(stop - 1) : nil)
  }

  func favouritesPage(after: String?, limit: UInt32) throws -> PhotoPage { PhotoPage(photos: [], next: nil) }

  func albumsPage(after: String?, limit: UInt32) throws -> AlbumPage { AlbumPage(albums: [], next: nil) }

  func album(albumId: String) throws -> Album? { nil }

  func albumPage(albumId: String, after: String?, limit: UInt32) throws -> PhotoPage {
    PhotoPage(photos: [], next: nil)
  }

  func photo(imageId: String) throws -> Photo? {
    guard imageId.hasPrefix("synthetic-"), let index = Int(imageId.dropFirst("synthetic-".count)),
      index < photoCount
    else { return nil }
    return make(index)
  }
}

/// One small picture for every synthetic tile.
final class SyntheticPictures: PictureSource, Sendable {
  private let path: String

  init() {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("cropwright-synthetic-tile.png")
    let renderer = UIGraphicsImageRenderer(size: CGSize(width: 120, height: 120))
    let data = renderer.pngData { context in
      UIColor.systemTeal.setFill()
      context.fill(CGRect(x: 0, y: 0, width: 120, height: 120))
    }
    try? data.write(to: url)
    path = url.path
  }

  func picture(imageId: String, kind: PictureKind, cancel: CancelToken) async throws -> String { path }
}

/// Stub mode with `-stub-shared-failing`: the first read of the shared albums, and the first of an album's
/// photos, fails as a store that cannot be read does, so the failure and its Try again can be looked at.
final class FailingOnceShared: SharedSource {
  struct Unreadable: LocalizedError {
    var errorDescription: String? { "The stub store could not be read." }
  }

  private let real: any SharedSource
  private let failed = Mutex(Set<String>())

  init(_ real: any SharedSource) { self.real = real }

  private func failOnce(_ read: String) throws {
    if failed.withLock({ $0.insert(read).inserted }) { throw Unreadable() }
  }

  func albumsPage(after: String?, limit: UInt32) throws -> SharedAlbumPage {
    try failOnce("albums")
    return try real.albumsPage(after: after, limit: limit)
  }

  func album(shareId: String, albumId: String) throws -> SharedAlbum? {
    try real.album(shareId: shareId, albumId: albumId)
  }

  func albumPage(shareId: String, albumId: String, after: String?, limit: UInt32) throws -> SharedPhotoPage {
    try failOnce("photos")
    return try real.albumPage(shareId: shareId, albumId: albumId, after: after, limit: limit)
  }

  func picture(shareId: String, imageId: String, kind: PictureKind, cancel: CancelToken) async throws -> String {
    try await real.picture(shareId: shareId, imageId: imageId, kind: kind, cancel: cancel)
  }
}
