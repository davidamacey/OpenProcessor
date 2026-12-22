import XCTest

/// Free up space, the deleting review and the status card in stub mode: each screen in its states, and the
/// confirmation that names the served count and size. `-stub-space loading|refusing|declined` sets what the
/// space and deleting screens meet (a held check, a refusing server, a "no" to the system's question).
@MainActor
final class SpaceUITests: CropwrightUITestCase {
  static let full = BackupStub.full

  /// The stub library holds three photos from before any age setting, all backed up by the stub server.
  private func openSpace(_ arguments: [String]) -> XCUIApplication {
    let app = openBackup(arguments)
    let link = element(app, "space.link")
    XCTAssertTrue(link.waitForExistence(timeout: 40), "the Free up space link")
    reveal(link, in: app)
    link.tap()
    return app
  }

  func testNeverTurnsFreeingUpOffAndSaysWhereToTurnItOn() {
    let app = launch(Self.full)
    openSettings(app)
    let picker = element(app, "settings.freeup")
    reveal(picker, in: app)
    picker.tap()
    let never = app.buttons["Never"]
    XCTAssertTrue(never.waitForExistence(timeout: 5), "the choice that turns freeing up off")
    never.tap()
    app.tabBars.buttons["Backup"].tap()
    let link = element(app, "space.link")
    XCTAssertTrue(link.waitForExistence(timeout: 40))
    reveal(link, in: app)
    link.tap()
    XCTAssertTrue(element(app, "space.off").waitForExistence(timeout: 20), "turned off, with where to turn it on")
    XCTAssertFalse(element(app, "space.free").exists, "nothing is offered")
  }

  func testTheStatusCardShowsTheLastBackupAndTheServersWords() {
    let app = openBackup(Self.full)
    XCTAssertTrue(element(app, "status.last").waitForExistence(timeout: 40))
    XCTAssertTrue(element(app, "status.server").waitForExistence(timeout: 20), "the served words")
  }

  func testLoadingWhileTheServerIsAsked() {
    let app = openSpace(Self.full + ["-stub-space", "loading"])
    XCTAssertTrue(element(app, "space.loading").waitForExistence(timeout: 10))
  }

  func testEmptyAfterEverythingWasFreed() {
    let app = openSpace(Self.full)
    let free = element(app, "space.free")
    XCTAssertTrue(free.waitForExistence(timeout: 40))
    reveal(free, in: app)
    free.tap()
    app.buttons["Delete 3 photos"].tap()
    let again = element(app, "space.again")
    XCTAssertTrue(again.waitForExistence(timeout: 20))
    again.tap()
    XCTAssertTrue(element(app, "space.empty").waitForExistence(timeout: 20), "nothing left, one next step")
    XCTAssertTrue(again.exists)
  }

  func testTheOfferNamesTheServedCountAndTheConfirmationRepeatsIt() {
    let app = openSpace(Self.full)
    let count = element(app, "space.count")
    XCTAssertTrue(count.waitForExistence(timeout: 40))
    XCTAssertTrue(count.label.contains("3"), count.label)
    let free = element(app, "space.free")
    reveal(free, in: app)
    free.tap()
    XCTAssertTrue(app.buttons["Delete 3 photos"].waitForExistence(timeout: 5), "the confirmation names the count")
    // The dialog is anchored to the list and has no Cancel button on this iOS: tapping outside it dismisses it.
    let outside = app.otherElements["PopoverDismissRegion"]
    if outside.waitForExistence(timeout: 3) {
      outside.tap()
    } else {
      app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.08)).tap()
    }
    XCTAssertTrue(free.waitForExistence(timeout: 5), "cancelling deletes nothing")
    XCTAssertTrue(app.buttons["Delete 3 photos"].waitForNonExistence(timeout: 5), "the dialog is gone")
  }

  func testConfirmingDeletesAndShowsTheResult() {
    let app = openSpace(Self.full)
    let free = element(app, "space.free")
    XCTAssertTrue(free.waitForExistence(timeout: 40))
    reveal(free, in: app)
    free.tap()
    app.buttons["Delete 3 photos"].tap()
    XCTAssertTrue(element(app, "space.done").waitForExistence(timeout: 20))
  }

  func testTheSystemsNoStopsAndSaysSo() {
    let app = openSpace(Self.full + ["-stub-space", "declined"])
    let free = element(app, "space.free")
    XCTAssertTrue(free.waitForExistence(timeout: 40))
    reveal(free, in: app)
    free.tap()
    app.buttons["Delete 3 photos"].tap()
    XCTAssertTrue(element(app, "space.done").waitForExistence(timeout: 20))
    XCTAssertTrue(app.staticTexts["Stopped"].exists)
  }

  func testFailedShowsTheServedSentence() {
    let app = openSpace(Self.full + ["-stub-space", "refusing"])
    let error = element(app, "space.error")
    XCTAssertTrue(error.waitForExistence(timeout: 40))
    XCTAssertFalse(error.label.isEmpty, "the server's sentence")
    XCTAssertTrue(element(app, "space.again").exists)
  }

  func testDeletingReviewIsOffAndSaysSoUntilASwitchIsOn() {
    let app = openBackup(Self.full)
    let link = element(app, "deleting.link")
    XCTAssertTrue(link.waitForExistence(timeout: 40))
    reveal(link, in: app)
    link.tap()
    XCTAssertTrue(element(app, "deleting.empty").waitForExistence(timeout: 10))
    XCTAssertTrue(element(app, "deleting.switch.up").exists, "the one next step")
    XCTAssertFalse(element(app, "deleting.trash").exists, "nothing is offered with the switches off")
  }
}
