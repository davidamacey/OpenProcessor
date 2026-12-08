import Foundation
import OPPhoneCore
import UIKit

@testable import Cropwright

func samplePhoto(_ imageId: String, taken: String? = "2026-03-10T09:00:00", favourite: Bool = false) -> Photo {
  Photo(
    imageId: imageId, aspect: 1.5, thumbhash: nil, takenLocal: taken, takenUtc: nil, favourite: favourite,
    inTimeline: true, media: .photo, durationS: nil, stackId: nil, stackPick: nil, badges: [],
    alt: "Photo " + imageId, updated: "2026-03-10T09:00:00Z", hdrKind: nil, contentEtag: nil)
}

/// A library in memory that reads like the core's store: months newest first with the undated last, photos
/// newest first, keyset pages. A test changes it between reads.
final class FakeReader: LibraryReading, @unchecked Sendable {
  struct Broken: Error {}

  private let lock = NSLock()
  private var photos: [Photo]
  private var albums: [Album] = []
  private var members: [String: [String]] = [:]
  private(set) var timelineReads = 0
  var failing = false

  init(_ photos: [Photo]) { self.photos = photos }

  func remove(_ imageId: String) { locked { photos.removeAll { $0.imageId == imageId } } }

  func replace(_ photo: Photo) {
    locked { photos = photos.map { $0.imageId == photo.imageId ? photo : $0 } }
  }

  func add(album: Album, members ids: [String]) {
    locked {
      albums.append(album)
      members[album.albumId] = ids
    }
  }

  private func locked<T>(_ work: () throws -> T) rethrows -> T {
    lock.lock()
    defer { lock.unlock() }
    return try work()
  }

  private static func month(_ photo: Photo) -> String { String((photo.takenLocal ?? "").prefix(7)) }

  private func newestFirst(_ list: [Photo]) -> [Photo] {
    list.sorted { ($0.takenLocal ?? "", $0.imageId) > ($1.takenLocal ?? "", $1.imageId) }
  }

  private func page(_ list: [Photo], after: String?, limit: UInt32) -> PhotoPage {
    let start = after.flatMap { Int($0) }.map { $0 + 1 } ?? 0
    let stop = min(list.count, start + Int(limit))
    return PhotoPage(photos: Array(list[min(start, stop)..<stop]), next: stop < list.count ? String(stop - 1) : nil)
  }

  func months() throws -> [MonthCount] {
    try locked {
      if failing { throw Broken() }
      let counts = Dictionary(grouping: photos, by: Self.month).mapValues(\.count)
      let dated = counts.keys.filter { !$0.isEmpty }.sorted(by: >)
      let order = dated + (counts[""] == nil ? [] : [""])
      return order.map { MonthCount(month: $0, count: UInt64(counts[$0] ?? 0)) }
    }
  }

  func timelinePage(month: String, after: String?, limit: UInt32) throws -> PhotoPage {
    try locked {
      if failing { throw Broken() }
      timelineReads += 1
      return page(newestFirst(photos.filter { Self.month($0) == month }), after: after, limit: limit)
    }
  }

  func favouritesPage(after: String?, limit: UInt32) throws -> PhotoPage {
    locked { page(newestFirst(photos.filter(\.favourite)), after: after, limit: limit) }
  }

  func albumsPage(after: String?, limit: UInt32) throws -> AlbumPage {
    locked { AlbumPage(albums: albums, next: nil) }
  }

  func album(albumId: String) throws -> Album? { locked { albums.first { $0.albumId == albumId } } }

  func albumPage(albumId: String, after: String?, limit: UInt32) throws -> PhotoPage {
    locked {
      let ids = members[albumId] ?? []
      let ordered = ids.compactMap { id in photos.first { $0.imageId == id } }
      return page(ordered, after: after, limit: limit)
    }
  }

  func photo(imageId: String) throws -> Photo? {
    try locked {
      if failing { throw Broken() }
      return photos.first { $0.imageId == imageId }
    }
  }
}

/// Pictures from a file made once; counts what was asked of it, and can hold every answer back.
final class FakePictures: PictureSource, @unchecked Sendable {
  private let lock = NSLock()
  private var asked: [String] = []
  private var parked: [CheckedContinuation<Void, Never>] = []
  private var holding = false
  private let path: String

  init() {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".png")
    let data = UIGraphicsImageRenderer(size: CGSize(width: 8, height: 8)).pngData { context in
      UIColor.red.setFill()
      context.fill(CGRect(x: 0, y: 0, width: 8, height: 8))
    }
    try? data.write(to: url)
    path = url.path
  }

  var requests: [String] { locked { asked } }

  /// From now on every answer waits until `release()`.
  func hold() { locked { holding = true } }

  func release() {
    let waiting = locked {
      holding = false
      defer { parked = [] }
      return parked
    }
    for waiter in waiting { waiter.resume() }
  }

  private func locked<T>(_ work: () -> T) -> T {
    lock.lock()
    defer { lock.unlock() }
    return work()
  }

  private func record(_ key: String) -> Bool {
    locked {
      asked.append(key)
      return holding
    }
  }

  private func park(_ waiter: CheckedContinuation<Void, Never>) { locked { parked.append(waiter) } }

  func picture(imageId: String, kind: PictureKind, cancel: CancelToken) async throws -> String {
    if record(ImageLoader.key(imageId, kind)) {
      await withCheckedContinuation { park($0) }
    }
    return path
  }
}

/// True once `condition` holds, polled for at most `seconds`.
func eventually(seconds: Double = 5, _ condition: () -> Bool) async -> Bool {
  let end = Date().addingTimeInterval(seconds)
  while Date() < end {
    if condition() { return true }
    try? await Task.sleep(nanoseconds: 20_000_000)
  }
  return condition()
}
