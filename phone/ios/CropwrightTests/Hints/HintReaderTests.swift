import CoreGraphics
import OPPhoneCore
import Testing
import UIKit

@testable import Cropwright

/// A hint payload stays inside the server's bounds, whatever Vision found.
@Suite struct HintShaperTests {
  private func line(_ text: String, _ box: [Double] = [0.1, 0.1, 0.5, 0.2], _ confidence: Double = 0.9)
    -> HintShaper.Line
  {
    HintShaper.Line(text: text, x1: box[0], y1: box[1], x2: box[2], y2: box[3], confidence: confidence)
  }

  private func lines(of payload: HintPayload?) -> [TextLine] {
    if case .text(let lines)? = payload { return lines }
    return []
  }

  @Test func atMostTwoHundredLinesAreKept() {
    let many = (0..<500).map { line("line \($0)") }
    #expect(lines(of: HintShaper.text(many)).count == HintShaper.maxLines)
  }

  @Test func aLineIsCutToTwoHundredCharactersAndAnEmptyOneIsDropped() {
    let kept = lines(of: HintShaper.text([line(String(repeating: "a", count: 500)), line("   ")]))
    #expect(kept.count == 1)
    #expect(kept.first?.text.unicodeScalars.count == HintShaper.maxLineCharacters)
  }

  @Test func aBoxIsClampedIntoThePictureAndADegenerateBoxIsDropped() {
    let kept = lines(of: HintShaper.text([line("a", [-0.2, 0.1, 1.4, 0.3]), line("b", [0.5, 0.5, 0.5, 0.9])]))
    #expect(kept.count == 1)
    #expect(kept.first.map { [$0.x1, $0.y1, $0.x2, $0.y2] } == [0, 0.1, 1, 0.3])
  }

  @Test func theLinesStopBeforeThePayloadPassesWhatTheServerTakes() throws {
    let long = (0..<200).map { line(String(repeating: "word ", count: 40) + "\($0)") }
    let kept = lines(of: HintShaper.text(long))
    let bytes = kept.reduce(0) { $0 + $1.text.utf8.count + 80 }
    #expect(bytes <= 32_768)
  }

  @Test func atMostThirtyStrongLabelsAreKeptStrongestFirst() throws {
    let found = (0..<100).map { HintShaper.Label(label: "label \($0)", confidence: Double($0) / 100) }
    guard case .labels(let labels)? = HintShaper.labels(found) else {
      Issue.record("no labels payload")
      return
    }
    #expect(labels.count == HintShaper.maxLabels)
    #expect(labels.first?.label == "label 99")
    #expect(labels.allSatisfy { $0.confidence >= HintShaper.weakestLabel })
  }

  @Test func aReadingWithNothingInItIsNotMade() {
    #expect(HintShaper.text([]) == nil)
    #expect(HintShaper.labels([HintShaper.Label(label: "x", confidence: 0.01)]) == nil)
  }

  @Test func aScoreOutsideTheFrameworksRangeIsNotSent() {
    #expect(HintShaper.score(name: "overallScore", value: 1.5, range: -1...1) == nil)
    #expect(HintShaper.score(name: "faceCaptureQuality", value: .nan, range: 0...1) == nil)
    #expect(HintShaper.score(name: "overallScore", value: -0.4, range: -1...1) != nil)
  }
}

/// Vision reads a picture on this machine: a rendered line of large text comes back as a text hint inside the
/// bounds, named by the framework and the OS.
@Suite struct HintReaderTests {
  @Test func renderedTextIsReadWithTheModelNamed() async throws {
    let size = CGSize(width: 1200, height: 300)
    let picture = UIGraphicsImageRenderer(size: size).image { context in
      UIColor.white.setFill()
      context.fill(CGRect(origin: .zero, size: size))
      let attributes: [NSAttributedString.Key: Any] = [
        .font: UIFont.boldSystemFont(ofSize: 140), .foregroundColor: UIColor.black,
      ]
      "HELLO WORLD".draw(at: CGPoint(x: 40, y: 60), withAttributes: attributes)
    }
    let image = try #require(picture.cgImage)
    let readout = await HintReader(osVersion: "test", kinds: [.text]).read(image, imageId: "p1")
    let text = readout.readings.first { $0.kind == .text }
    #expect(text?.model == "Vision, iOS test")
    guard case .text(let lines)? = text?.payload else {
      Issue.record("no text reading; unread: \(readout.unread)")
      return
    }
    #expect(lines.contains { $0.text.uppercased().contains("HELLO") })
    #expect(lines.allSatisfy { $0.x1 < $0.x2 && $0.y1 < $0.y2 && $0.y2 <= 1 })
  }

  @Test func aKindTheServerDoesNotKeepIsNeitherReadNorReportedUnread() async throws {
    let size = CGSize(width: 600, height: 200)
    let picture = UIGraphicsImageRenderer(size: size).image { context in
      UIColor.white.setFill()
      context.fill(CGRect(origin: .zero, size: size))
    }
    let image = try #require(picture.cgImage)
    let readout = await HintReader(osVersion: "test", kinds: [.aesthetics]).read(image, imageId: "p1")
    #expect(readout.readings.allSatisfy { $0.kind == .aesthetics })
    #expect(!readout.unread.contains(.text) && !readout.unread.contains(.labels) && !readout.unread.contains(.quality))
  }
}
