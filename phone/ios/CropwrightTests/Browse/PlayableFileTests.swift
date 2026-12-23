import AVFoundation
import CoreVideo
import OPPhoneCore
import Testing

@testable import Cropwright

/// The core keeps a download under the photo's id, with no extension (`Cache::path` in op_phone_core), and says its type
/// apart. The player has to read such a file, or a video and a Live Photo's clip never play.
struct PlayableFileTests {
  private static let clips: [(AVFileType, String?)] = [
    (.mp4, "video/mp4"), (.mov, "video/quicktime"), (.mp4, "application/octet-stream"), (.mov, nil),
  ]

  @Test(arguments: clips)
  func aClipKeptUnderThePhotosIdPlays(type: AVFileType, served: String?) async throws {
    let clip = try await Self.clip(type)
    defer { try? FileManager.default.removeItem(at: clip.deletingLastPathComponent()) }
    let file = OriginalFile(path: clip.path, sizeBytes: 0, contentType: served)
    let asset = AVURLAsset.playing(file)
    #expect(try await asset.load(.isPlayable))
    #expect(try await asset.loadTracks(withMediaType: .video).count == 1)
  }

  /// Ten grey frames, written by the system's own encoder to a file named as the core names it.
  private static func clip(_ type: AVFileType) async throws -> URL {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let named = folder.appendingPathComponent(type == .mov ? "clip.mov" : "clip.mp4")
    let writer = try AVAssetWriter(outputURL: named, fileType: type)
    let input = AVAssetWriterInput(
      mediaType: .video,
      outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 64, AVVideoHeightKey: 64])
    let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
    writer.add(input)
    #expect(writer.startWriting())
    writer.startSession(atSourceTime: .zero)
    for frame in 0..<10 {
      while !input.isReadyForMoreMediaData { try await Task.sleep(for: .milliseconds(5)) }
      var buffer: CVPixelBuffer?
      CVPixelBufferCreate(nil, 64, 64, kCVPixelFormatType_32BGRA, nil, &buffer)
      #expect(adaptor.append(try #require(buffer), withPresentationTime: CMTime(value: Int64(frame), timescale: 10)))
    }
    input.markAsFinished()
    await writer.finishWriting()
    #expect(writer.status == .completed)
    let kept = folder.appendingPathComponent("0b6f6c3e52f04a619d3c1f0f4ea3c1aa")
    try FileManager.default.moveItem(at: named, to: kept)
    return kept
  }
}
