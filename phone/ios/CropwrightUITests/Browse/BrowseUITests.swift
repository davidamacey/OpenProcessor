import XCTest

/// The browse screens in stub mode: each in its states, the viewer, the info sheet and a withdrawal.
@MainActor
final class BrowseUITests: CropwrightUITestCase {
  func testTimelineShowsThePhotoUnderItsMonthWithItsAltText() {
    let app = launch(stubTabs("full"))
    let tile = firstTile(app)
    XCTAssertTrue(tile.waitForExistence(timeout: 30), "a tile")
    XCTAssertFalse(tile.label.isEmpty, "the tile is read out with the served alt text")
    XCTAssertTrue(element(app, "June 2019").waitForExistence(timeout: 5), "the month heading")
  }

  func testTimelineLoadingEmptyAndFailedStates() {
    let loading = launch(stubTabs("full", ["-stub-delay", "30"]))
    XCTAssertTrue(element(loading, "Reading your library").waitForExistence(timeout: 15), "loading")
    loading.terminate()
    let empty = launch(stubTabs("empty"))
    XCTAssertTrue(element(empty, "No photos yet").waitForExistence(timeout: 30), "empty")
    XCTAssertTrue(empty.buttons["browse.retry"].exists, "empty offers the next step")
    empty.terminate()
    let failed = launch(stubTabs("refusing"))
    XCTAssertTrue(element(failed, "Could not read your library").waitForExistence(timeout: 30), "failed")
    XCTAssertTrue(failed.buttons["browse.retry"].exists, "failed offers a retry")
  }

  func testWhatWasOpenedBeforeOpensAgainOfflineWithTheOfflineSentence() {
    fillTheStore()
    let app = launch(stubTabs("offline"), reset: false)
    XCTAssertTrue(firstTile(app).waitForExistence(timeout: 30), "the photo is still there")
    XCTAssertTrue(element(app, "browse.banner").waitForExistence(timeout: 20), "the offline note is shown")
    XCTAssertTrue(
      element(app, "You are offline. Photos you opened before are still here.").exists, "in the app's words")
  }

  func testAlbumsFavouritesAndAnAlbumsPhotos() {
    let app = launch(stubTabs("full"))
    app.tabBars.buttons["Albums"].tap()
    XCTAssertTrue(app.buttons["albums.favourites"].waitForExistence(timeout: 15), "the favourites row")
    let album = app.buttons["album.row.0b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa"]
    XCTAssertTrue(album.waitForExistence(timeout: 30), "the stub's album")
    album.tap()
    XCTAssertTrue(firstTile(app).waitForExistence(timeout: 20), "the album's photo")
    app.navigationBars.buttons.firstMatch.tap()
    app.buttons["albums.favourites"].tap()
    XCTAssertTrue(element(app, "No favorites yet").waitForExistence(timeout: 15), "no favorites yet")
  }

  func testViewerTogglesTheHeartShowsTheOriginalAndTheInfo() {
    let app = launch(stubTabs("full", ["-stub-cellular"]))
    XCTAssertTrue(firstTile(app).waitForExistence(timeout: 30))
    firstTile(app).tap()
    let heart = app.buttons["viewer.favourite"]
    XCTAssertTrue(heart.waitForExistence(timeout: 15), "the viewer opens")
    XCTAssertEqual(heart.label, "Add to favorites")
    heart.tap()
    let marked = expectation(
      for: NSPredicate(format: "label == %@", "Remove from favorites"), evaluatedWith: heart)
    wait(for: [marked], timeout: 15)
    let original = app.buttons["viewer.original"]
    XCTAssertTrue(original.waitForExistence(timeout: 15), "the original is offered")
    XCTAssertTrue(original.label.hasPrefix("Show HDR original"), "with its size once known: \(original.label)")
    original.tap()
    waitUntilGone(original)
    app.buttons["viewer.info"].tap()
    XCTAssertTrue(app.navigationBars["Info"].waitForExistence(timeout: 15), "the info sheet")
    XCTAssertTrue(element(app, "info.list").waitForExistence(timeout: 15), "its details")
    app.buttons["info.close"].tap()
    app.buttons["viewer.close"].tap()
    XCTAssertTrue(firstTile(app).waitForExistence(timeout: 10), "back on the grid")
  }

  func testAWithdrawnPhotoLeavesTheOpenViewer() {
    let app = launch(stubTabs("full", ["-stub-withdraw-after", "12"]))
    XCTAssertTrue(firstTile(app).waitForExistence(timeout: 30))
    firstTile(app).tap()
    let close = app.buttons["viewer.close"]
    XCTAssertTrue(close.waitForExistence(timeout: 10), "the viewer is open")
    waitUntilGone(close, timeout: 40)
    XCTAssertTrue(element(app, "No photos yet").waitForExistence(timeout: 15), "the grid shows the library is empty")
  }

  func testAFailedFavoriteSaysWhyUntilTheNextAct() {
    fillTheStore()
    let app = launch(stubTabs("offline"), reset: false)
    openViewer(app)
    app.buttons["viewer.favourite"].tap()
    let issue = element(app, "viewer.issue")
    XCTAssertTrue(issue.waitForExistence(timeout: 15), "the heart that did nothing says why")
    XCTAssertEqual(issue.label, "You are offline. Photos you opened before are still here.")
    app.buttons["viewer.info"].tap()
    let close = app.buttons["info.close"]
    XCTAssertTrue(close.waitForExistence(timeout: 15))
    close.tap()
    waitUntilGone(issue)
  }

  func testAnUnreadableCoverSaysSoAndOffersTryAgain() {
    fillTheStore()
    let app = launch(stubTabs("offline"), reset: false)
    openViewer(app)
    let failure = element(app, "viewer.cover.failure")
    XCTAssertTrue(failure.waitForExistence(timeout: 20), "a photo that stays covered says why")
    let retry = app.buttons["viewer.cover.retry"]
    XCTAssertTrue(retry.exists)
    let said = app.staticTexts.matching(NSPredicate(format: "label == %@", failure.label))
    XCTAssertEqual(said.count, 1, "the cover and the picture failed alike: said once")
    retry.tap()
    XCTAssertTrue(failure.waitForExistence(timeout: 15), "still offline, still said")
  }

  func testTheInfoSheetShowsWhatThePhonesRead() {
    let app = launch(stubTabs("full"))
    openViewer(app)
    app.buttons["viewer.info"].tap()
    XCTAssertTrue(element(app, "info.list").waitForExistence(timeout: 15))
    let hint = element(app, "info.hint")
    var swipes = 0
    while !hint.exists && swipes < 8 {
      app.swipeUp()
      swipes += 1
    }
    XCTAssertTrue(hint.exists, "the served reading of a phone")
    XCTAssertEqual(hint.label, "Labels from the phone · Anna's iPhone · Vision, iOS 26.1")
  }

  func testARefusedCameraSaysSoAndOffersSettingsAndTheTypedAddress() {
    let app = launch(["-stub", "full", "-stub-camera", "denied"])
    let scan = app.buttons["connect.scan"]
    XCTAssertTrue(scan.waitForExistence(timeout: 15))
    scan.tap()
    XCTAssertTrue(element(app, "scan.denied").waitForExistence(timeout: 10), "not a black screen")
    XCTAssertTrue(app.buttons["scan.settings"].exists)
    let typed = app.buttons["scan.type"]
    XCTAssertTrue(typed.exists)
    typed.tap()
    XCTAssertTrue(app.textFields["connect.address"].waitForExistence(timeout: 10))
    waitUntilGone(typed)
  }

  /// Ten thousand tiles scrolled fast; the signpost metric is recorded, no bar is set.
  func testScrollingTenThousandTilesIsMeasured() {
    let app = launch(stubTabs("full", ["-stub-tiles", "10000"]))
    let grid = app.collectionViews["browse.grid"]
    XCTAssertTrue(grid.waitForExistence(timeout: 30), "the grid")
    XCTAssertTrue(firstTile(app).waitForExistence(timeout: 30), "its first tile")
    let options = XCTMeasureOptions()
    options.iterationCount = 3
    measure(metrics: [XCTOSSignpostMetric.scrollDecelerationMetric], options: options) {
      grid.swipeUp(velocity: .fast)
      grid.swipeUp(velocity: .fast)
    }
  }
}
