import XCTest

/// Live Text in the viewer (VisionKit's `ImageAnalyzer`, https://developer.apple.com/documentation/visionkit/imageanalyzer):
/// text in the picture can be selected and copied. A simulator has no Live Text analyzer, so there it is a device row.
@MainActor
final class LiveTextUITests: CropwrightUITestCase {
  func testTextInAPhotoCanBeSelectedAndCopied() throws {
    #if targetEnvironment(simulator)
      throw XCTSkip("the simulator has no Live Text analyzer: a device row")
    #else
      let sample = try HdrUITests.sample("text_sample", "png")
      let app = launch(stubTabs("full", ["-stub-hdr-sample", sample, "-stub-hdr-kind", "none"]))
      openViewer(app)
      // A standard-range photo shows its preview and fetches the original when asked.
      let original = app.buttons["viewer.original"]
      XCTAssertTrue(original.waitForExistence(timeout: 15), "the original is offered")
      original.tap()
      waitUntilGone(original, timeout: 30)
      // The analysis starts after the person stays on the photo (LiveTextModel.dwell) and takes a moment on the phone.
      let line = app.windows.firstMatch.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
      let copy = element(app, "Copy")
      var attempts = 0
      while !copy.exists && attempts < 6 {
        sleep(2)
        line.press(forDuration: 1.0)
        _ = copy.waitForExistence(timeout: 3)
        attempts += 1
      }
      XCTAssertTrue(copy.exists, "selecting text in the picture offers Copy")
    #endif
  }
}
