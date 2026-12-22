import Foundation
@preconcurrency import OPPhoneCore
import Photos

/// One resource of one asset, as the core names it.
struct ResourceKey: Hashable, Sendable {
  let localRef: String
  let kind: ResourceKind
}

/// A file handed to the session: its resource, and the SHA-256 of what it held when the core planned it. The photo may
/// be edited while its file is on the way, so the server's answer is about these bytes and not about the resource.
struct SentFile: Hashable, Sendable {
  let key: ResourceKey
  let sha256: String
}

extension ResourceKind {
  static let all: [ResourceKind] = [
    .photo, .video, .pairedVideo, .fullSizePhoto, .fullSizeVideo, .adjustmentData, .alternatePhoto,
  ]

  init?(word: String) {
    guard let kind = Self.all.first(where: { $0.word == word }) else { return nil }
    self = kind
  }

  /// The kind's word in the names of exported files and of upload tasks.
  var word: String {
    switch self {
    case .photo: "photo"
    case .video: "video"
    case .pairedVideo: "paired_video"
    case .fullSizePhoto: "full_size_photo"
    case .fullSizeVideo: "full_size_video"
    case .adjustmentData: "adjustment_data"
    case .alternatePhoto: "alternate_photo"
    }
  }
}

/// Why a resource could not be written to a file. Each has the code the core records and the shell's
/// own sentence the Backup screen shows.
enum ExportFailure: Error, Equatable {
  /// The asset is no longer among the photos the app may read.
  case assetGone
  /// The asset no longer has this resource (it changed while the pass ran).
  case resourceGone
  /// The original is only in iCloud and may not be downloaded now.
  case needsNetwork
  /// Photos could not write it, or the core could not read the file.
  case failed

  var code: String {
    switch self {
    case .assetGone: "asset_gone"
    case .resourceGone: "resource_gone"
    case .needsNetwork: "icloud_original"
    case .failed: "export_failed"
    }
  }

  var sentence: String {
    switch self {
    case .assetGone:
      String(localized: "This photo is no longer among the photos Cropwright may read.")
    case .resourceGone:
      String(localized: "This photo changed while it was read. It is read again on the next backup.")
    case .needsNetwork:
      String(
        localized: "The original is in iCloud. Turn on Download originals from iCloud, or leave Low Data Mode.")
    case .failed:
      String(localized: "This photo could not be read from the iPhone's library.")
    }
  }
}

/// Writes one resource of an asset to a file: PhotoKit in the app, a fake in the tests and stub mode.
protocol ResourceWriter: Sendable {
  /// Writes the `kind` resource of the asset `identifier` to `file`, which does not exist yet; with
  /// `network`, Photos may download it from iCloud.
  func write(_ kind: ResourceKind, of identifier: String, to file: URL, network: Bool) async throws
}

/// The files the core reads and the upload session sends. PhotoKit gives no random access to a
/// resource, so each new or changed resource is written to a file once; the core hashes that file in
/// one pass and the upload sends the same file. The folder is in Caches and never holds more than the
/// budget of files waiting for their upload.
struct ResourceExporter: Sendable {
  /// How far into the upload queue a batch looks for its own resources after the check.
  static let queueWindow: UInt32 = 10_000
  let writer: any ResourceWriter
  let folder: URL
  let budgetBytes: Int64
  /// The resources asked of the core at once; the budget is looked at between batches.
  let batch: UInt32

  init(writer: any ResourceWriter, folder: URL, budgetBytes: Int64 = 1_000_000_000, batch: UInt32 = 50) {
    self.writer = writer
    self.folder = folder
    self.budgetBytes = budgetBytes
    self.batch = batch
  }

  func file(for key: ResourceKey) -> URL {
    folder.appendingPathComponent(key.localRef + "-" + key.kind.word, isDirectory: false)
  }

  /// Writes the resource and answers its file.
  func export(_ key: ResourceKey, identifier: String, network: Bool) async throws -> URL {
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let target = file(for: key)
    try? FileManager.default.removeItem(at: target)
    do {
      try await writer.write(key.kind, of: identifier, to: target, network: network)
    } catch {
      try? FileManager.default.removeItem(at: target)
      throw error is ExportFailure ? error : ExportFailure.failed
    }
    return target
  }

  /// The resume data of a cut-off upload, and the bytes it goes on sending.
  private struct Resume: Codable {
    let sha256: String
    let data: Data
  }

  private func resumeFile(for key: ResourceKey) -> URL {
    file(for: key).appendingPathExtension("resume")
  }

  /// Keeps the resume data of a cut-off upload beside its file.
  func keepResume(_ data: Data, of sent: SentFile) {
    let resume = try? PropertyListEncoder().encode(Resume(sha256: sent.sha256, data: data))
    try? resume?.write(to: resumeFile(for: sent.key), options: [.atomic])
  }

  /// Hands out the resume data once, when it is of these bytes: resuming the upload of the file before an edit would
  /// send the old photo in the name of the new one.
  func takeResume(of sent: SentFile) -> Data? {
    let file = resumeFile(for: sent.key)
    defer { try? FileManager.default.removeItem(at: file) }
    guard let kept = try? Data(contentsOf: file),
      let resume = try? PropertyListDecoder().decode(Resume.self, from: kept), resume.sha256 == sent.sha256
    else { return nil }
    return resume.data
  }

  /// Removes the file and any resume data kept beside it.
  func remove(_ key: ResourceKey) {
    try? FileManager.default.removeItem(at: file(for: key))
    try? FileManager.default.removeItem(at: resumeFile(for: key))
  }

  func holds(_ key: ResourceKey) -> Bool {
    FileManager.default.fileExists(atPath: file(for: key).path)
  }

  /// The bytes of the files waiting in the folder.
  func heldBytes() -> Int64 {
    let files =
      (try? FileManager.default.contentsOfDirectory(
        at: folder, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles])) ?? []
    return files.reduce(0) { total, file in
      total + Int64((try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
    }
  }

  var overBudget: Bool { heldBytes() >= budgetBytes }
}

extension PhotoKitLibrary: ResourceWriter {
  /// The resource's data arrives in chunks that go straight into the file (`DataRequestFile`), so a large video is
  /// never held whole in memory, and cancelling the task ends the read.
  func write(_ kind: ResourceKind, of identifier: String, to file: URL, network: Bool) async throws {
    let options = Self.backupFetchOptions()
    guard let asset = PHAsset.fetchAssets(withLocalIdentifiers: [identifier], options: options).firstObject else {
      throw ExportFailure.assetGone
    }
    let resources = PHAssetResource.assetResources(for: asset)
    guard let resource = resources.first(where: { ResourceKind(photoKit: $0.type) == kind }) else {
      throw ExportFailure.resourceGone
    }
    let request = PHAssetResourceRequestOptions()
    request.isNetworkAccessAllowed = network
    do {
      try await DataRequestFile.write(
        to: file,
        start: { received, ended in
          PHAssetResourceManager.default().requestData(
            for: resource, options: request, dataReceivedHandler: received, completionHandler: ended)
        },
        cancel: { PHAssetResourceManager.default().cancelDataRequest($0) })
    } catch let error as PHPhotosError where error.code == .networkAccessRequired {
      throw ExportFailure.needsNetwork
    }
  }
}

/// Stub mode writes a few bytes per resource, different for each.
extension StubLibrary: ResourceWriter {
  func write(_ kind: ResourceKind, of identifier: String, to file: URL, network: Bool) async throws {
    try Data((identifier + "/" + kind.word).utf8).write(to: file)
  }
}
