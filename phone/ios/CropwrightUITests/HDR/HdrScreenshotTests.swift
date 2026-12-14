import XCTest

/// The viewer of an HDR photo in its two states (shown in HDR, and waiting for the ask on a metered network), at
/// the default and the largest text size, in portrait and landscape. Run by `scripts/screens.sh` and `scripts/test.sh`.
@MainActor
final class HdrScreenshotTests: ScreenshotUITestCase {
  private struct State {
    let name: String
    let extra: [String]
    /// A metered network waits for the ask, so the original is offered; a free one loads it by itself, so the button
    /// goes. (The HDR badge is no anchor: a simulator has no HDR display and never shows it, HdrUITests.)
    let asksFirst: Bool
  }

  func testTheHdrViewerInEveryState() throws {
    let sample = try HdrUITests.sample("apple_gainmap_v1", "jpg")
    let sizes: [(String, [String])] = [
      ("text-default", []),
      ("text-xxxl", ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXXXL"]),
    ]
    let states = [
      State(name: "viewer-hdr", extra: [], asksFirst: false),
      State(name: "viewer-hdr-ask", extra: ["-stub-cellular"], asksFirst: true),
    ]
    let only = ProcessInfo.processInfo.environment["OP_SHOT_ONLY"]
    for (sizeName, sizeArguments) in sizes {
      for state in states where only == nil || state.name.hasPrefix(only ?? "") {
        let hdr = ["-stub-hdr-sample", sample, "-stub-hdr-kind", "gain_map"]
        let app = launch(stubTabs("full", hdr + state.extra) + sizeArguments)
        XCUIDevice.shared.orientation = .portrait
        openViewer(app)
        let original = app.buttons["viewer.original"]
        if state.asksFirst {
          expectShown(original, "\(state.name) \(sizeName): the original is offered", timeout: 30)
        } else {
          waitUntilGone(original, timeout: 30)
        }
        Thread.sleep(forTimeInterval: 1.5)
        save(app, "\(state.name)_\(sizeName)_portrait")
        XCUIDevice.shared.orientation = .landscapeLeft
        Thread.sleep(forTimeInterval: 1.0)
        save(app, "\(state.name)_\(sizeName)_landscape")
        XCUIDevice.shared.orientation = .portrait
        app.terminate()
      }
    }
  }
}
