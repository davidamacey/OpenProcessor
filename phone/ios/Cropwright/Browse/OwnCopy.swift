import OPPhoneCore
import Photos

/// The person's own copy of a photo, for the viewer's HDR source order: the phone's copy first, the stored
/// original only when the phone has no copy to show.
protocol OwnCopyReading: Sendable {
  /// Whether the phone holds a copy of this photo that backup recorded.
  func holds(imageId: String) async -> Bool
  /// The copy's bytes, or nil when the phone cannot give them without a network (Optimise Storage).
  func data(imageId: String) async -> Data?
}

/// Backup's record of which asset of the phone is which photo of the library.
protocol LocalRefLooking: Sendable {
  func localRefForImage(imageId: String) throws -> String?
}

extension Backup: LocalRefLooking {}

/// The copy in Photos. `requestImageDataAndOrientation` gives the file's data, not a rendered image, so a gain
/// map or a PQ or HLG image arrives whole. Nothing is downloaded from iCloud for the viewer.
/// https://developer.apple.com/documentation/photos/phimagemanager/requestimagedataandorientation(for:options:resulthandler:)
struct PhotoKitOwnCopy: OwnCopyReading {
  let backup: any LocalRefLooking
  let references: any ReferenceResolving

  func holds(imageId: String) async -> Bool { (try? backup.localRefForImage(imageId: imageId)) != nil }

  func data(imageId: String) async -> Data? {
    guard let ref = try? backup.localRefForImage(imageId: imageId),
      let identifier = await references.identifier(for: ref),
      let asset = PHAsset.fetchAssets(withLocalIdentifiers: [identifier], options: nil).firstObject
    else { return nil }
    let options = PHImageRequestOptions()
    options.version = .original
    options.deliveryMode = .highQualityFormat
    options.isNetworkAccessAllowed = false
    return await withCheckedContinuation { continuation in
      PHImageManager.default().requestImageDataAndOrientation(for: asset, options: options) { data, _, _, _ in
        continuation.resume(returning: data)
      }
    }
  }
}

/// Stub mode with `-stub-own-copy` (and `-stub-hdr-sample`): the phone "holds" every photo, and its copy is the
/// sample file, so the own-copy path can be tried without Photos.
struct StubOwnCopy: OwnCopyReading {
  let path: String

  func holds(imageId: String) async -> Bool { true }

  func data(imageId: String) async -> Data? {
    try? Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe)
  }
}

/// No copy on this phone (a stub run without the flag, or the sign-in screens).
struct NoOwnCopy: OwnCopyReading {
  func holds(imageId: String) async -> Bool { false }

  func data(imageId: String) async -> Data? { nil }
}

enum OwnCopy {
  static func current(
    backup: any LocalRefLooking, references: any ReferenceResolving,
    arguments: [String] = ProcessInfo.processInfo.arguments
  ) -> any OwnCopyReading {
    guard StubLaunch(arguments: arguments) != nil else {
      return PhotoKitOwnCopy(backup: backup, references: references)
    }
    guard arguments.contains("-stub-own-copy"), let stub = HdrStub(arguments: arguments) else { return NoOwnCopy() }
    return StubOwnCopy(path: stub.path)
  }
}
