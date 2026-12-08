import Testing
import UIKit

@testable import Cropwright

@MainActor
private final class CountingAnalyzer: TextAnalyzing {
  private(set) var seen = 0

  func analyze(_ image: UIImage) async -> LiveTextResult? {
    seen += 1
    return nil
  }
}

private actor Waits {
  private(set) var asked: [Duration] = []

  func note(_ wait: Duration) { asked.append(wait) }
}

private func picture() -> UIImage { UIGraphicsImageRenderer(size: CGSize(width: 4, height: 4)).image { _ in } }

/// Live Text reads a photo only when the person stays on it.
@MainActor
@Suite struct LiveTextModelTests {
  @Test func aPhotoTheViewerLeavesBeforeThePauseIsNeverRead() async {
    let analyzer = CountingAnalyzer()
    let model = LiveTextModel(
      analyzer: analyzer, supported: true, pause: { _ in try await Task.sleep(for: .seconds(60)) })
    let image = picture()
    let waiting = Task { await model.settle(on: image) }
    waiting.cancel()
    await waiting.value
    #expect(analyzer.seen == 0)
  }

  @Test func aPhotoThePersonStaysOnIsReadOnceAfterTheDwell() async {
    let analyzer = CountingAnalyzer()
    let waits = Waits()
    let model = LiveTextModel(analyzer: analyzer, supported: true, pause: { await waits.note($0) })
    let image = picture()
    await model.settle(on: image)
    await model.settle(on: image)
    #expect(analyzer.seen == 1)
    #expect(await waits.asked == [LiveTextModel.dwell])
  }

  @Test func aNewPictureOnThePageIsReadAgain() async {
    let analyzer = CountingAnalyzer()
    let model = LiveTextModel(analyzer: analyzer, supported: true, pause: { _ in })
    await model.settle(on: picture())
    await model.settle(on: picture())
    #expect(analyzer.seen == 2)
  }

  @Test func aDeviceThatCannotReadTextNeverStartsAnAnalysis() async {
    let analyzer = CountingAnalyzer()
    let model = LiveTextModel(analyzer: analyzer, supported: false, pause: { _ in })
    await model.settle(on: picture())
    #expect(analyzer.seen == 0)
  }

  @Test func theDwellIsAPauseNotAFlicker() {
    #expect(LiveTextModel.dwell >= .milliseconds(300))
  }
}
