import XCTest

/// The albums other people share with the person, in stub mode (the contract's example share): listed apart from
/// the person's own, opened read-only, and with no act that changes a photo.
@MainActor
final class SharedAlbumsUITests: CropwrightUITestCase {
  private func sharedRow(_ app: XCUIApplication) -> XCUIElement {
    app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'shared.row.'")).firstMatch
  }

  func testASharedAlbumIsListedApartAndItsPhotoOpensReadOnly() {
    let app = launch(stubTabs("full"))
    app.tabBars.buttons["Albums"].tap()
    let row = sharedRow(app)
    XCTAssertTrue(row.waitForExistence(timeout: 30), "the shared album")
    XCTAssertTrue(element(app, "Shared with you").exists, "under its own heading")
    XCTAssertTrue(row.label.contains("Trip to Lisbon"), "named as the share names it: \(row.label)")
    XCTAssertTrue(row.label.contains("Ana"), "with who shared it: \(row.label)")
    row.tap()
    let tile = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'shared.tile.'")).firstMatch
    XCTAssertTrue(tile.waitForExistence(timeout: 20), "the album's photo")
    tile.tap()
    XCTAssertTrue(app.buttons["shared.viewer.close"].waitForExistence(timeout: 15), "the viewer opens")
    XCTAssertTrue(element(app, "shared.viewer.caption").waitForExistence(timeout: 10), "what the share lets out")
    for edit in ["viewer.favourite", "viewer.info", "viewer.original", "viewer.play", "viewer.live"] {
      XCTAssertFalse(app.buttons[edit].exists, "\(edit) is not offered on a shared photo")
    }
    app.buttons["shared.viewer.close"].tap()
    XCTAssertTrue(tile.waitForExistence(timeout: 10), "back on the album")
  }

  func testTheOwnAlbumsAreNotMixedWithTheSharedOnes() {
    let app = launch(stubTabs("full"))
    app.tabBars.buttons["Albums"].tap()
    XCTAssertTrue(sharedRow(app).waitForExistence(timeout: 30))
    XCTAssertTrue(app.buttons["album.row.0b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa"].exists, "the person's own album stays")
  }

  func testSharedAlbumsThatCannotBeReadSaySoAndOfferTryAgain() {
    let app = launch(stubTabs("full", ["-stub-shared-failing"]))
    XCTAssertTrue(firstTile(app).waitForExistence(timeout: 30), "the library is read")
    app.tabBars.buttons["Albums"].tap()
    XCTAssertTrue(element(app, "shared.failure").waitForExistence(timeout: 30), "not a missing section")
    app.buttons["shared.retry"].tap()
    let row = sharedRow(app)
    XCTAssertTrue(row.waitForExistence(timeout: 15), "the shared album after a second read")
    row.tap()
    XCTAssertTrue(element(app, "shared.album.failure").waitForExistence(timeout: 15))
    app.buttons["shared.album.retry"].tap()
    let tile = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'shared.tile.'")).firstMatch
    XCTAssertTrue(tile.waitForExistence(timeout: 15), "the album's photo after a second read")
  }

  func testNoSharedHeadingWhenNothingIsShared() {
    let app = launch(stubTabs("empty"))
    app.tabBars.buttons["Albums"].tap()
    XCTAssertTrue(element(app, "No albums yet. Albums made in your library appear here.").waitForExistence(timeout: 30))
    XCTAssertFalse(element(app, "Shared with you").exists)
  }
}
