import XCTest

/// Launch arguments of the browse screens (stub mode; the full list is in `Cropwright/Support/StubLaunch.swift`).
/// The core is opened with the scenario because the stage is "register"; without it the library is the full one.
///
///     -stub-tiles <n>            the grid reads n photos made in memory (the scroll check)
///     -stub-withdraw-after <s>   s seconds after the tabs open, the core forgets the library (a withdrawal)
///     -stub-shared-failing       the first read of the shared albums, and of one album's photos, fails
extension CropwrightUITestCase {
  func stubTabs(_ scenario: String, _ extra: [String] = []) -> [String] {
    ["-stub", scenario, "-stub-stage", "register", "-stub-start", "tabs"] + extra
  }

  /// Any element with this text as its label or identifier (Backup tests pass identifiers, browse tests labels).
  func element(_ app: XCUIApplication, _ text: String) -> XCUIElement {
    app.descendants(matching: .any).matching(NSPredicate(format: "label == %@ OR identifier == %@", text, text))
      .firstMatch
  }

  func firstTile(_ app: XCUIApplication) -> XCUIElement {
    app.collectionViews["browse.grid"].cells.firstMatch
  }

  func waitUntilGone(_ element: XCUIElement, timeout: TimeInterval = 20) {
    let gone = expectation(for: NSPredicate(format: "exists == false"), evaluatedWith: element)
    wait(for: [gone], timeout: timeout)
  }

  /// A first run that reads the library into the phone's store, then ends, so the next run can be offline.
  func fillTheStore() {
    let app = launch(stubTabs("full"))
    XCTAssertTrue(firstTile(app).waitForExistence(timeout: 30), "the first run shows the photo")
    app.terminate()
  }

  func openViewer(_ app: XCUIApplication) {
    let tile = firstTile(app)
    expectShown(tile, "the first photo of the grid", timeout: 30)
    tile.tap()
    expectShown(app.buttons["viewer.close"], "the viewer opens", timeout: 15)
  }
}
