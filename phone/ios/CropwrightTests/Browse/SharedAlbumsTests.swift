import Foundation
import OPPhoneCore
import Testing
import UIKit

@testable import Cropwright

func sampleShared(_ albumId: String, share: String = "s1", name: String = "Trip") -> SharedAlbum {
  SharedAlbum(
    shareId: share, albumId: albumId, name: name, coverImageId: nil, count: 3, sort: "position",
    sharedBy: "Ana", details: .coarse, allowDownload: false, updated: "2026-12-01T10:00:00Z")
}

func sampleSharedPhoto(_ imageId: String, share: String = "s1", album: String = "a1") -> SharedPhoto {
  SharedPhoto(
    shareId: share, albumId: album, imageId: imageId, position: 1, aspect: 1.5, thumbhash: nil,
    takenLocal: nil, takenUtc: nil, place: nil, fileName: nil, alt: "Photo " + imageId)
}

/// Shared albums in memory, served in pages of a fixed size so a test sees the cursor followed.
final class FakeShared: SharedSource, @unchecked Sendable {
  struct Withdrawn: Error {}

  private let lock = NSLock()
  private let albums: [SharedAlbum]
  private let photos: [String: [SharedPhoto]]
  private let pageSize: Int
  private let path: String
  private var pictureCalls: [String] = []
  var withdrawn: Set<String> = []

  init(albums: [SharedAlbum], photos: [String: [SharedPhoto]] = [:], pageSize: Int = 2) {
    self.albums = albums
    self.photos = photos
    self.pageSize = pageSize
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".png")
    let data = UIGraphicsImageRenderer(size: CGSize(width: 8, height: 8)).pngData { context in
      UIColor.blue.setFill()
      context.fill(CGRect(x: 0, y: 0, width: 8, height: 8))
    }
    try? data.write(to: url)
    path = url.path
  }

  var pictureRequests: [String] { lock.withLock { pictureCalls } }

  private func page<T>(_ list: [T], after: String?) -> ([T], String?) {
    let start = after.flatMap { Int($0) }.map { $0 + 1 } ?? 0
    let stop = min(list.count, start + pageSize)
    return (Array(list[min(start, stop)..<stop]), stop < list.count ? String(stop - 1) : nil)
  }

  func albumsPage(after: String?, limit: UInt32) throws -> SharedAlbumPage {
    let (items, next) = page(albums, after: after)
    return SharedAlbumPage(albums: items, next: next)
  }

  func album(shareId: String, albumId: String) throws -> SharedAlbum? {
    albums.first { $0.shareId == shareId && $0.albumId == albumId }
  }

  func albumPage(shareId: String, albumId: String, after: String?, limit: UInt32) throws -> SharedPhotoPage {
    let (items, next) = page(photos[shareId + "/" + albumId] ?? [], after: after)
    return SharedPhotoPage(photos: items, next: next)
  }

  func picture(shareId: String, imageId: String, kind: PictureKind, cancel: CancelToken) async throws -> String {
    lock.withLock { pictureCalls.append(shareId + "/" + imageId) }
    if withdrawn.contains(imageId) { throw Withdrawn() }
    return path
  }
}

@Suite struct SharedListsTests {
  @Test func everyAlbumIsReadAcrossThePagesOfTheCursor() throws {
    let fake = FakeShared(albums: ["a1", "a2", "a3", "a4", "a5"].map { sampleShared($0) }, pageSize: 2)
    #expect(try SharedLists.albums(fake).map(\.albumId) == ["a1", "a2", "a3", "a4", "a5"])
  }

  @Test func anAlbumsPhotosAreReadInTheServedOrderAndOnlyOfThatShare() throws {
    let album = sampleShared("a1")
    let fake = FakeShared(
      albums: [album],
      photos: [
        "s1/a1": ["p3", "p1", "p2"].map { sampleSharedPhoto($0) },
        "s2/a1": [sampleSharedPhoto("other", share: "s2")],
      ])
    #expect(try SharedLists.photos(fake, of: album).map(\.imageId) == ["p3", "p1", "p2"])
  }

  @Test func noAlbumsReadsAsAnEmptyList() throws {
    #expect(try SharedLists.albums(FakeShared(albums: [])).isEmpty)
  }

  @Test func anAlbumIsNamedByItsShareToo() {
    #expect(sampleShared("a1", share: "s1").rowId != sampleShared("a1", share: "s2").rowId)
  }
}

@Suite struct SharedImageLoaderTests {
  @Test func aPictureIsFetchedThroughTheShareOnceAndThenKeptInMemory() async {
    let fake = FakeShared(albums: [])
    let loader = SharedImageLoader(pictures: fake)
    for _ in 0..<2 {
      guard case .image = await loader.image(shareId: "s1", imageId: "p1", kind: .thumbnail) else {
        Issue.record("no picture")
        return
      }
    }
    #expect(fake.pictureRequests == ["s1/p1"])
    #expect(loader.cached("p1", .thumbnail) != nil)
    #expect(loader.cached("p1", .preview) == nil)
  }

  @Test func aWithdrawnPhotoSaysWhyAndLeavesNothingInMemory() async {
    let fake = FakeShared(albums: [])
    fake.withdrawn = ["p1"]
    let loader = SharedImageLoader(pictures: fake)
    guard case .failed(let sentence) = await loader.image(shareId: "s1", imageId: "p1", kind: .preview) else {
      Issue.record("a withdrawn photo gave a picture")
      return
    }
    #expect(!sentence.isEmpty)
    #expect(loader.cached("p1", .preview) == nil)
  }

  @Test func forgettingAPhotoDropsBothPictures() async {
    let loader = SharedImageLoader(pictures: FakeShared(albums: []))
    _ = await loader.image(shareId: "s1", imageId: "p1", kind: .thumbnail)
    _ = await loader.image(shareId: "s1", imageId: "p1", kind: .preview)
    await loader.forget(["p1"])
    #expect(loader.cached("p1", .thumbnail) == nil)
    #expect(loader.cached("p1", .preview) == nil)
  }
}

@MainActor
@Suite struct SharedAlbumsHubTests {
  @Test func aReadOfTheFeedBringsTheSharedAlbumItsPhotoAndItsPictureIntoTheHub() async throws {
    let rig = try HubRig()
    #expect(try SharedLists.albums(rig.hub.sharedReader).isEmpty)
    await rig.hub.refresh()
    let albums = try SharedLists.albums(rig.hub.sharedReader)
    #expect(albums.map(\.name) == ["Trip to Lisbon"])
    let photos = try SharedLists.photos(rig.hub.sharedReader, of: albums[0])
    #expect(photos.count == 1)
    let outcome = await rig.hub.sharedLoader.image(
      shareId: albums[0].shareId, imageId: photos[0].imageId, kind: .thumbnail)
    guard case .image = outcome else {
      Issue.record("the stub serves a picture through the share")
      return
    }
  }

  @Test func aSharedAlbumIsNotMixedIntoTheOwnAlbumList() async throws {
    let rig = try HubRig()
    await rig.hub.refresh()
    let own = try rig.hub.reader.albumsPage(after: nil, limit: 50).albums
    let shared = try SharedLists.albums(rig.hub.sharedReader)
    #expect(own.count == 1, "the person's own album list holds only the person's own album")
    #expect(shared.count == 1)
  }
}
