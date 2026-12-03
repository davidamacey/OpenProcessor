import ImageIO
import OPPhoneCore
import UIKit

/// What a picture request came to.
enum PictureOutcome: Sendable {
  case image(UIImage)
  /// The sentence to show: the core's or the server's own.
  case failed(String)
  /// The store no longer holds the photo; nothing was asked of the server.
  case gone
  /// The tile left the prefetch window before its turn came.
  case skipped
}

/// Decoded pictures kept in memory. `NSCache` is documented as safe to use from several threads.
final class PictureMemory: @unchecked Sendable {
  private let cache = NSCache<NSString, UIImage>()

  init(limit: Int = 800) { cache.countLimit = limit }

  func image(_ key: String) -> UIImage? { cache.object(forKey: key as NSString) }

  func store(_ image: UIImage, for key: String) { cache.setObject(image, forKey: key as NSString) }

  func remove(_ key: String) { cache.removeObject(forKey: key as NSString) }

  func removeAll() { cache.removeAllObjects() }
}

/// At most `limit` pictures are fetched at once; the rest wait their turn in order.
actor LoadGate {
  private let limit: Int
  private var used = 0
  private var waiting: [CheckedContinuation<Void, Never>] = []

  init(limit: Int) { self.limit = limit }

  func enter() async {
    if used < limit {
      used += 1
    } else {
      await withCheckedContinuation { waiting.append($0) }
    }
  }

  func leave() {
    if waiting.isEmpty {
      used -= 1
    } else {
      waiting.removeFirst().resume()
    }
  }
}

/// Thumbnails and previews for the screens: from memory, else through the core's picture cache (which
/// fetches from the server only what it does not hold). It never asks for a photo the store no longer
/// holds, fetches only what lies within the grid's prefetch window, and fetches a few at a time.
actor ImageLoader {
  nonisolated let memory = PictureMemory()
  private let reader: LibraryReading
  private let pictures: PictureSource
  private let gate = LoadGate(limit: 6)
  private var wanted: Set<String> = []
  private var inflight: [String: Task<PictureOutcome, Never>] = [:]

  init(reader: LibraryReading, pictures: PictureSource) {
    self.reader = reader
    self.pictures = pictures
  }

  nonisolated static func key(_ imageId: String, _ kind: PictureKind) -> String {
    (kind == .thumbnail ? "t:" : "p:") + imageId
  }

  /// A picture already decoded in memory.
  nonisolated func cached(_ imageId: String, _ kind: PictureKind) -> UIImage? {
    memory.image(Self.key(imageId, kind))
  }

  /// A picture a tile or the viewer asks for now: always wanted.
  func image(_ imageId: String, kind: PictureKind) async -> PictureOutcome {
    wanted.insert(imageId)
    return await obtain(imageId, kind: kind)
  }

  /// Fetch the thumbnails of `imageIds` (the visible tiles and one screen on each side) and forget the
  /// wish for every other tile: one still waiting its turn when the window moves on is not fetched.
  func prefetch(_ imageIds: [String]) {
    wanted = Set(imageIds)
    for imageId in imageIds where memory.image(Self.key(imageId, .thumbnail)) == nil {
      if inflight[Self.key(imageId, .thumbnail)] != nil { continue }
      Task { _ = await self.obtain(imageId, kind: .thumbnail) }
    }
  }

  private func obtain(_ imageId: String, kind: PictureKind) async -> PictureOutcome {
    let key = Self.key(imageId, kind)
    if let hit = memory.image(key) { return .image(hit) }
    if let running = inflight[key] { return await running.value }
    let task = Task { await self.fetch(imageId, kind: kind, key: key) }
    inflight[key] = task
    let outcome = await task.value
    inflight[key] = nil
    return outcome
  }

  /// Drop what is held for photos the feed withdrew (or for everything after a reset).
  func forget(_ imageIds: [String], everything: Bool) {
    if everything {
      memory.removeAll()
      return
    }
    for imageId in imageIds {
      memory.remove(Self.key(imageId, .thumbnail))
      memory.remove(Self.key(imageId, .preview))
    }
  }

  private func fetch(_ imageId: String, kind: PictureKind, key: String) async -> PictureOutcome {
    do {
      guard try reader.photo(imageId: imageId) != nil else { return .gone }
    } catch {
      return .failed(await BrowseWords.sentence(for: error))
    }
    await gate.enter()
    guard !Task.isCancelled, kind == .preview || wanted.contains(imageId) else {
      await gate.leave()
      return .skipped
    }
    let outcome = await load(imageId, kind: kind, key: key)
    await gate.leave()
    return outcome
  }

  private func load(_ imageId: String, kind: PictureKind, key: String) async -> PictureOutcome {
    let token = CancelToken()
    do {
      let path = try await withTaskCancellationHandler {
        try await pictures.picture(imageId: imageId, kind: kind, cancel: token)
      } onCancel: {
        token.cancel()
      }
      let unreadable = PictureOutcome.failed(String(localized: "This picture could not be read."))
      guard let decoded = UIImage(contentsOfFile: path) else { return unreadable }
      guard let ready = await decoded.byPreparingForDisplay() else { return unreadable }
      memory.store(ready, for: key)
      return .image(ready)
    } catch PhoneError.gone {
      return .gone
    } catch {
      return .failed(await BrowseWords.sentence(for: error))
    }
  }
}

/// Pictures made from what the core hands over.
enum PictureMaking {
  /// The blurred stand-in a tile shows until its thumbnail arrives, decoded by the core from the
  /// photo's ThumbHash.
  static func placeholder(_ thumbhash: String?) -> UIImage? {
    guard let thumbhash, let decoded = try? decodeThumbhash(thumbhash: thumbhash) else { return nil }
    guard decoded.width > 0, let provider = CGDataProvider(data: Data(decoded.rgba) as CFData) else { return nil }
    let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue)
    guard
      let image = CGImage(
        width: Int(decoded.width), height: Int(decoded.height), bitsPerComponent: 8, bitsPerPixel: 32,
        bytesPerRow: Int(decoded.width) * 4, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: info,
        provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    else { return nil }
    return UIImage(cgImage: image)
  }

  /// A stored original, decoded no larger than `maxPixel` on its long side (a 48 megapixel photo
  /// would not fit in memory whole).
  @concurrent
  static func downsampled(path: String, maxPixel: Int = 4096) async -> UIImage? {
    guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil) else { return nil }
    let options: [CFString: Any] = [
      kCGImageSourceCreateThumbnailFromImageAlways: true,
      kCGImageSourceCreateThumbnailWithTransform: true,
      kCGImageSourceShouldCacheImmediately: true,
      kCGImageSourceThumbnailMaxPixelSize: maxPixel,
    ]
    guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
    return UIImage(cgImage: image)
  }
}
