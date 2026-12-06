import CoreGraphics
import Foundation
import OPPhoneCore
import Testing

@testable import Cropwright

private func asset(_ number: Int) -> UploadedAsset {
  UploadedAsset(localRef: "ref\(number)", imageId: "img\(number)")
}

/// The core's list of uploaded assets, in pages, with the marker it keeps: a marked asset is not listed again.
private final class FakeAssets: HintAssets, @unchecked Sendable {
  private let lock = NSLock()
  private var waiting: [UploadedAsset]
  private var marks: [String] = []
  private(set) var limits: [UInt32] = []

  init(_ count: Int) { waiting = (0..<count).map(asset) }

  var marked: [String] { lock.withLock { marks } }

  /// Keyset paging like the core's: the cursor is the last asset's number, never a position in a list that
  /// shrinks as assets are marked.
  func uploadedAssets(after: String?, limit: UInt32) throws -> UploadedPage {
    lock.withLock {
      limits.append(limit)
      let floor = after.flatMap { Int($0) } ?? -1
      let unread = waiting.filter { !marks.contains($0.localRef) && Int($0.localRef.dropFirst(3)) ?? 0 > floor }
      let items = Array(unread.prefix(Int(limit)))
      let last = items.last.flatMap { Int($0.localRef.dropFirst(3)) }
      return UploadedPage(items: items, next: items.count < unread.count ? last.map(String.init) : nil)
    }
  }

  func markHinted(localRefs: [String], nowMs: Int64) throws -> UInt64 {
    lock.withLock { marks += localRefs }
    return UInt64(localRefs.count)
  }
}

private final class FakeQueue: HintQueue, @unchecked Sendable {
  private let lock = NSLock()
  private var queued: [HintReading] = []
  private(set) var flushes = 0
  var refusing: Set<String> = []

  struct Refused: Error {}

  var readings: [HintReading] { lock.withLock { queued } }

  func enqueue(readings: [HintReading]) throws -> UInt32 {
    if let bad = readings.first(where: { refusing.contains($0.imageId) }) { _ = bad; throw Refused() }
    lock.withLock { queued += readings }
    return UInt32(readings.count)
  }

  func flush(cancel: CancelToken) async throws -> HintFlush {
    lock.withLock { flushes += 1 }
    return HintFlush(
      sent: UInt32(readings.count), stored: 0, dropped: 0, droppedSentence: nil, refused: 0, refusal: nil,
      remaining: 0)
  }
}

private struct FakeHintPictures: HintPictures {
  var missing: Set<String> = []

  func image(localRef: String) async -> CGImage? {
    if missing.contains(localRef) { return nil }
    let context = CGContext(
      data: nil, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 4, space: CGColorSpaceCreateDeviceRGB(),
      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
    return context?.makeImage()
  }
}

private struct FakeHintReader: PictureReading {
  func read(_ image: CGImage, imageId: String) async -> HintReadout {
    HintReadout(
      readings: [
        HintReading(
          imageId: imageId, kind: .quality, model: "Vision, iOS test",
          payload: .score(name: "faceCaptureQuality", value: 0.5))
      ], unread: [])
  }
}

@Suite struct HintRunTests {
  private func run(
    _ assets: FakeAssets, _ queue: FakeQueue, pictures: FakeHintPictures = FakeHintPictures(), perRun: Int = 100
  ) async throws -> HintRunSummary {
    let hint = HintRun(
      assets: assets, queue: queue, pictures: pictures, reader: FakeHintReader(), photosPerRun: perRun)
    return try await hint.run(cancel: CancelToken())
  }

  @Test func eachBackedUpPhotoIsReadOnceItsReadingsQueuedAndTheQueueFlushed() async throws {
    let assets = FakeAssets(3)
    let queue = FakeQueue()
    let summary = try await run(assets, queue)
    #expect(summary.read == 3 && summary.queued == 3)
    #expect(queue.readings.map(\.imageId) == ["img0", "img1", "img2"])
    #expect(assets.marked == ["ref0", "ref1", "ref2"])
    #expect(queue.flushes == 1)
    // A second run finds nothing left: a marked photo is not read again.
    let again = try await run(assets, queue)
    #expect(again.read == 0)
    #expect(queue.readings.count == 3)
  }

  @Test func aRunReadsAtMostTheBoundAndTheRestWaitForTheNextRun() async throws {
    let assets = FakeAssets(10)
    let queue = FakeQueue()
    let first = try await run(assets, queue, perRun: 4)
    #expect(first.read == 4)
    #expect(assets.marked.count == 4)
    let second = try await run(assets, queue, perRun: 4)
    #expect(second.read == 4)
    #expect(Set(assets.marked).count == 8, "no photo twice")
  }

  @Test func aPhotoThePhoneCannotPictureNowIsLeftUnmarkedForALaterRun() async throws {
    let assets = FakeAssets(2)
    let queue = FakeQueue()
    let summary = try await run(assets, queue, pictures: FakeHintPictures(missing: ["ref0"]))
    #expect(summary.unavailable == 1 && summary.read == 1)
    #expect(assets.marked == ["ref1"])
  }

  @Test func readingsTheCoreRefusesAreCountedAndThePhotoIsNotReadAgain() async throws {
    let assets = FakeAssets(2)
    let queue = FakeQueue()
    queue.refusing = ["img0"]
    let summary = try await run(assets, queue)
    #expect(summary.refused == 1 && summary.queued == 1)
    #expect(assets.marked == ["ref0", "ref1"])
  }

  @Test func theCoreIsAskedForNoMoreThanThePagesizeAtATime() async throws {
    let assets = FakeAssets(120)
    _ = try await run(assets, FakeQueue(), perRun: 120)
    #expect(assets.limits.allSatisfy { $0 <= HintRun.pageSize })
  }
}
