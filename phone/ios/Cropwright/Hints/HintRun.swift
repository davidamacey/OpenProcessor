import CoreGraphics
import Foundation
import OPPhoneCore
import Photos
import UIKit

/// The core's record of the photos already backed up that this phone still holds.
protocol HintAssets: Sendable {
  func uploadedAssets(after: String?, limit: UInt32) throws -> UploadedPage
  func markHinted(localRefs: [String], nowMs: Int64) throws -> UInt64
}

extension Backup: HintAssets {}

/// The core's queue of readings, sent when the network allows.
protocol HintQueue: Sendable {
  func enqueue(readings: [HintReading]) throws -> UInt32
  func flush(cancel: CancelToken) async throws -> HintFlush
}

extension Hints: HintQueue {}

/// A photo's picture as the readers want it: small, loaded by the system.
protocol HintPictures: Sendable {
  func image(localRef: String) async -> CGImage?
}

/// Something that reads one picture; `HintReader` is Vision's.
protocol PictureReading: Sendable {
  func read(_ image: CGImage, imageId: String) async -> HintReadout
}

extension HintReader: PictureReading {}

/// PhotoKit loads the picture at the size asked, so no full-size original is held in memory
/// (https://developer.apple.com/documentation/photos/phimagemanager/requestimage(for:targetsize:contentmode:options:resulthandler:)).
/// Nothing is fetched from iCloud for a reading: a photo that is only there is read when it is back.
struct PhotoKitPictures: HintPictures {
  static let longSide: CGFloat = 1280
  let references: any ReferenceResolving

  func image(localRef: String) async -> CGImage? {
    guard let identifier = await references.identifier(for: localRef),
      let asset = PHAsset.fetchAssets(withLocalIdentifiers: [identifier], options: nil).firstObject
    else { return nil }
    let options = PHImageRequestOptions()
    options.deliveryMode = .highQualityFormat
    options.resizeMode = .fast
    options.isNetworkAccessAllowed = false
    options.isSynchronous = false
    let target = CGSize(width: Self.longSide, height: Self.longSide)
    let manager = PHImageManager.default()
    return await withCheckedContinuation { continuation in
      manager.requestImage(for: asset, targetSize: target, contentMode: .aspectFit, options: options) { image, _ in
        continuation.resume(returning: image?.cgImage)
      }
    }
  }
}

/// What one run of the reader did.
struct HintRunSummary: Equatable {
  /// Photos read.
  var read = 0
  /// Readings handed to the core's queue.
  var queued = 0
  /// Photos the phone could not give a picture of just now; they are tried again in a later run.
  var unavailable = 0
  /// Photos whose readings the core would not take; they are not read again.
  var refused = 0
}

/// Where the last run stopped looking: the core's page cursor, kept across runs.
/// `UserDefaults` is thread-safe (https://developer.apple.com/documentation/foundation/userdefaults).
struct HintCursor: @unchecked Sendable {
  static let key = "hint_cursor"

  let defaults: UserDefaults

  var after: String? { defaults.string(forKey: Self.key) }

  func save(_ after: String?) { defaults.set(after, forKey: Self.key) }
}

/// One run of the on-device reader: the backed-up photos still on the phone that no reading has covered, oldest
/// first, until `photosPerRun` of them are read; each is read once, its readings go to the core's queue and the
/// photo is marked read. A photo with no picture here does not count; a run looks at no more than `lookedPerRead`
/// times its bound and the next one goes on from there, so a long stretch of iCloud-only photos is passed. The
/// queue is flushed at the end (the core keeps what the network did not let out).
struct HintRun: Sendable {
  /// The most photos one run reads: a processing task is given minutes on power, and Vision runs four requests
  /// on each photo. The server serves no figure for this.
  static let photosPerRun = 100
  static let pageSize: UInt32 = 50
  /// The most photos one run looks at, for each one it may read.
  static let lookedPerRead = 10

  let assets: any HintAssets
  let queue: any HintQueue
  let pictures: any HintPictures
  let reader: any PictureReading
  let cursor: HintCursor
  var photosPerRun = HintRun.photosPerRun
  var now: @Sendable () -> Int64 = { Int64(Date().timeIntervalSince1970 * 1000) }

  func run(cancel: CancelToken) async throws -> HintRunSummary {
    var summary = HintRunSummary()
    var after = cursor.after
    let mostLooked = photosPerRun * Self.lookedPerRead
    var looked = 0
    repeat {
      let room = min(Int(Self.pageSize), photosPerRun - summary.read, mostLooked - looked)
      let page = try unread(after: after, limit: UInt32(max(1, room)))
      var done: [String] = []
      for asset in page.items {
        if cancel.isCancelled() { break }
        looked += 1
        guard let image = await pictures.image(localRef: asset.localRef) else {
          summary.unavailable += 1
          continue
        }
        let readout = await reader.read(image, imageId: asset.imageId)
        done.append(asset.localRef)
        summary.read += 1
        guard !readout.readings.isEmpty else { continue }
        do {
          summary.queued += Int(try queue.enqueue(readings: readout.readings))
        } catch {
          summary.refused += 1
        }
      }
      if !done.isEmpty { _ = try assets.markHinted(localRefs: done, nowMs: now()) }
      // A page cut short by a cancel is looked at again.
      if cancel.isCancelled() { break }
      after = page.next
      cursor.save(after)
    } while after != nil && summary.read < photosPerRun && looked < mostLooked
    _ = try? await queue.flush(cancel: cancel)
    return summary
  }

  /// A cursor the core will not take is forgotten, so the next run starts from the oldest again.
  private func unread(after: String?, limit: UInt32) throws -> UploadedPage {
    do {
      return try assets.uploadedAssets(after: after, limit: limit)
    } catch {
      cursor.save(nil)
      throw error
    }
  }
}
