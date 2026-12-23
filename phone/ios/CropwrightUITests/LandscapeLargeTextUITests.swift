import XCTest

/// The phone held sideways at the largest text size: the least room a screen gets.
@MainActor
final class LandscapeLargeTextUITests: CropwrightUITestCase {
  override func tearDown() async throws {
    XCUIDevice.shared.orientation = .portrait
  }

  func testTheViewerSaysAFailureInFullAboveItsButtons() {
    fillTheStore()
    let largest = ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXXXL"]
    let app = launch(stubTabs("offline") + largest, reset: false)
    openViewer(app)
    let sentence = app.staticTexts["viewer.cover.failure"]
    expectShown(sentence, "the sentence of the failure", timeout: 30)
    turn(app, to: .landscape)
    // One line of it is about 52 points high; the whole sentence needs two.
    XCTAssertGreaterThan(sentence.frame.height, 80, "the sentence is cut to one line")
    for id in ["viewer.cover.retry", "viewer.original"] {
      XCTAssertTrue(app.buttons[id].isHittable, id)
    }
  }
}
