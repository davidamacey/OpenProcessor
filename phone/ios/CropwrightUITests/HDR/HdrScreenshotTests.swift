import XCTest

/// The viewer of an HDR photo in its two states (shown in HDR, and waiting for the ask on a metered network), at
/// the default and the largest text size, in portrait and landscape. Run by `scripts/screens.sh`.
@MainActor
final class HdrScreenshotTests: CropwrightUITestCase {
  private struct State {
    let name: String
    let extra: [String]
    let waitFor: String
  }

  private func save(_ app: XCUIApplication, _ name: String) {
    let screenshot = app.screenshot()
    let attachment = XCTAttachment(screenshot: screenshot)
    attachment.name = name
    attachment.lifetime = .keepAlways
    add(attachment)
    guard let folder = ProcessInfo.processInfo.environment["OP_SHOT_DIR"] else { return }
    let url = URL(fileURLWithPath: folder, isDirectory: true)
    try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    try? screenshot.pngRepresentation.write(to: url.appendingPathComponent(name + ".png"))
  }

  func testTheHdrViewerInEveryState() throws {
    // Only `scripts/screens.sh` takes the pictures; the ordinary UI run leaves them to it.
    guard ProcessInfo.processInfo.environment["OP_SHOT_DIR"] != nil else { return }
    let sample = try HdrUITests.sample("gainmap_hevc_16x16", "heic")
    let sizes: [(String, [String])] = [
      ("text-default", []),
      ("text-xxxl", ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXXXL"]),
    ]
    let states = [
      State(name: "viewer-hdr", extra: [], waitFor: "viewer.hdr"),
      State(name: "viewer-hdr-ask", extra: ["-stub-cellular"], waitFor: "viewer.original"),
    ]
    let only = ProcessInfo.processInfo.environment["OP_SHOT_ONLY"]
    for (sizeName, sizeArguments) in sizes {
      for state in states where only == nil || state.name.hasPrefix(only ?? "") {
        let hdr = ["-stub-hdr-sample", sample, "-stub-hdr-kind", "gain_map"]
        let app = launch(stubTabs("full", hdr + state.extra) + sizeArguments)
        XCUIDevice.shared.orientation = .portrait
        openViewer(app)
        _ = element(app, state.waitFor).waitForExistence(timeout: 30)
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
