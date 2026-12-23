import XCTest

/// Proves that the sweep's landscape pictures show the screen as a person holding the phone sideways sees it: where the
/// app says a text is, the picture has letters. The size alone does not prove it (a picture can have the right size and
/// hold the screen a quarter turn off, cut at the edge).
@MainActor
final class LandscapeScreenshotTests: ScreenshotUITestCase {
  func testALandscapePictureShowsEveryTextWhereTheAppHasIt() {
    let app = launch(["-stub", "full", "-stub-start", "tabs"])
    openSettings(app)
    expectShown(element(app, "settings.wifi"), "the Settings screen")
    turn(app, to: .landscape)
    Thread.sleep(forTimeInterval: 1.0)
    let window = app.windows.firstMatch.frame
    let bar = app.tabBars.firstMatch.frame
    let texts = app.staticTexts.allElementsBoundByIndex.map(\.frame)
      .filter { !$0.isEmpty && window.contains($0) && !$0.intersects(bar) }
    let places = texts + app.tabBars.buttons.allElementsBoundByIndex.map(\.frame)
    XCTAssertGreaterThanOrEqual(places.count, 6, "texts and tabs to look for: \(places)")

    let picture = ScreenPicture.take()
    XCTAssertNil(picture.fault(expecting: .landscape, window: window.size))
    XCTAssertEqual(picture.blank(among: places), [], "places with a text that are blank in the picture")

    let turned = picture.quarterTurned()
    XCTAssertNil(turned.fault(expecting: .landscape, window: window.size), "the size does not tell a turned picture")
    XCTAssertFalse(turned.blank(among: places).isEmpty, "a picture a quarter turn off is told from an upright one")
    XCUIDevice.shared.orientation = .portrait
  }
}
