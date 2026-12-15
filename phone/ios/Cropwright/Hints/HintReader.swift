import CoreGraphics
import Foundation
import OPPhoneCore
import Vision

/// Shapes what Vision found into the readings the server takes: inside the server's bounds (the core refuses a
/// reading outside them and queues none of its batch), never more than a person's photo can hold.
enum HintShaper {
  static let maxLines = 200
  static let maxLineCharacters = 200
  static let maxLabels = 30
  static let maxLabelCharacters = 100
  static let maxNameCharacters = 60
  /// The server keeps a payload of at most 32 KB; the lines stop at a little under it.
  static let payloadBudget = 30_000
  /// A label Vision is hardly sure of says nothing.
  static let weakestLabel = 0.1

  struct Line: Equatable {
    let text: String
    let x1: Double
    let y1: Double
    let x2: Double
    let y2: Double
    let confidence: Double
  }

  struct Label: Equatable {
    let label: String
    let confidence: Double
  }

  private static func unit(_ value: Double) -> Double { min(1, max(0, value.isFinite ? value : 0)) }

  static func text(_ found: [Line]) -> HintPayload? {
    var lines: [TextLine] = []
    var size = 0
    for line in found {
      let text = String(String.UnicodeScalarView(line.text.unicodeScalars.prefix(maxLineCharacters)))
        .trimmingCharacters(in: .whitespacesAndNewlines)
      let box = [line.x1, line.y1, line.x2, line.y2].map(unit)
      guard !text.isEmpty, box[0] < box[2], box[1] < box[3], lines.count < maxLines else { continue }
      let cost = text.utf8.count * 2 + 100
      guard size + cost <= payloadBudget else { break }
      size += cost
      lines.append(
        TextLine(
          text: text, x1: box[0], y1: box[1], x2: box[2], y2: box[3], confidence: unit(line.confidence)))
    }
    return lines.isEmpty ? nil : .text(lines: lines)
  }

  static func labels(_ found: [Label]) -> HintPayload? {
    let strongest =
      found
      .filter { $0.confidence.isFinite && $0.confidence >= weakestLabel && !$0.label.isEmpty }
      .sorted { $0.confidence > $1.confidence }
      .prefix(maxLabels)
      .map {
        LabelScore(
          label: String(String.UnicodeScalarView($0.label.unicodeScalars.prefix(maxLabelCharacters))),
          confidence: unit($0.confidence))
      }
    return strongest.isEmpty ? nil : .labels(labels: Array(strongest))
  }

  /// A score the framework named; a number outside the framework's range is not sent.
  static func score(name: String, value: Double, range: ClosedRange<Double>) -> HintPayload? {
    guard value.isFinite, range.contains(value), !name.isEmpty, name.unicodeScalars.count <= maxNameCharacters
    else { return nil }
    return .score(name: name, value: value)
  }
}

/// What reading one photo gave: the readings, and the kinds Vision could not read on this device.
struct HintReadout {
  var readings: [HintReading] = []
  var unread: [HintKind] = []
}

/// Reads one photo with Apple's Vision requests (the Swift Vision API of iOS 18). The picture is already
/// downscaled by whoever loaded it; the readings carry the framework and OS version as `model`. It reads only the
/// `kinds` the server's configuration names (the kinds the library keeps): a kind the server would drop is not read.
/// https://developer.apple.com/documentation/vision
struct HintReader: Sendable {
  let model: String
  let kinds: Set<HintKind>

  init(osVersion: String, kinds: Set<HintKind>) {
    model = "Vision, iOS \(osVersion)"
    self.kinds = kinds
  }

  func read(_ image: CGImage, imageId: String) async -> HintReadout {
    var out = HintReadout()
    func add(_ kind: HintKind, _ payload: HintPayload?) {
      guard let payload else { return }
      out.readings.append(HintReading(imageId: imageId, kind: kind, model: model, payload: payload))
    }
    if kinds.contains(.text) {
      do { add(.text, HintShaper.text(try await Self.lines(in: image))) } catch { out.unread.append(.text) }
    }
    if kinds.contains(.labels) {
      do { add(.labels, HintShaper.labels(try await Self.labels(in: image))) } catch { out.unread.append(.labels) }
    }
    if kinds.contains(.quality) {
      do {
        let quality = try await Self.faceQuality(in: image)
        add(.quality, quality.flatMap { HintShaper.score(name: "faceCaptureQuality", value: $0, range: 0...1) })
      } catch { out.unread.append(.quality) }
    }
    if kinds.contains(.aesthetics) {
      do {
        let overall = try await CalculateImageAestheticsScoresRequest().perform(on: image).overallScore
        add(.aesthetics, HintShaper.score(name: "overallScore", value: Double(overall), range: -1...1))
      } catch { out.unread.append(.aesthetics) }
    }
    return out
  }

  private static func lines(in image: CGImage) async throws -> [HintShaper.Line] {
    let observations = try await RecognizeTextRequest().perform(on: image)
    return observations.compactMap { observation in
      guard let best = observation.topCandidates(1).first else { return nil }
      let box = observation.boundingBox.cgRect
      // Vision's origin is the lower left; the server's boxes start at the upper left.
      return HintShaper.Line(
        text: best.string, x1: box.minX, y1: 1 - box.maxY, x2: box.maxX, y2: 1 - box.minY,
        confidence: Double(best.confidence))
    }
  }

  private static func labels(in image: CGImage) async throws -> [HintShaper.Label] {
    try await ClassifyImageRequest().perform(on: image).map {
      HintShaper.Label(label: $0.identifier, confidence: Double($0.confidence))
    }
  }

  /// The best capture quality among the faces, or nil when there is no face.
  private static func faceQuality(in image: CGImage) async throws -> Double? {
    let faces = try await DetectFaceCaptureQualityRequest().perform(on: image)
    return faces.compactMap { $0.captureQuality?.score }.max().map(Double.init)
  }
}
