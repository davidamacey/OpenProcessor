import XCTest

/// The Backup screen in stub mode: its four states, the access step, and the album picker.
/// `-stub-photos full|limited|denied|undetermined` sets the stub library's access.
@MainActor
final class BackupUITests: CropwrightUITestCase {
  static let full = BackupStub.full

  func testLoadingWhileTheFirstPassReadsThePhotos() {
    let app = openBackup(Self.full + ["-stub-delay", "30"])
    XCTAssertTrue(element(app, "backup.loading").waitForExistence(timeout: 10))
  }

  func testEmptyWhenThereIsNothingToBackUp() {
    let app = openBackup(["-stub", "empty", "-stub-start", "tabs"])
    XCTAssertTrue(element(app, "backup.empty").waitForExistence(timeout: 20))
    XCTAssertTrue(element(app, "backup.scope").exists, "the one next step")
  }

  func testRefusedAccessOffersTheSettingsApp() {
    let app = openBackup(Self.full + ["-stub-photos", "denied"])
    XCTAssertTrue(element(app, "backup.settings").waitForExistence(timeout: 15))
  }

  func testFailedShowsTheServedSentence() {
    let app = openBackup(["-stub", "refusing", "-stub-stage", "register", "-stub-start", "tabs"])
    let error = app.staticTexts["backup.error"]
    XCTAssertTrue(error.waitForExistence(timeout: 30))
    XCTAssertEqual(error.label, "This photo is not available to phones.", "the stub's served refusal")
    XCTAssertTrue(element(app, "backup.now").exists)
  }

  func testFullShowsTheCountsAndBackUpNow() {
    let app = openBackup(Self.full)
    let backedUp = element(app, "backup.count.backedUp")
    XCTAssertTrue(backedUp.waitForExistence(timeout: 30))
    XCTAssertTrue(element(app, "backup.count.waiting").exists)
    XCTAssertTrue(element(app, "backup.count.failed").exists)
    let now = element(app, "backup.now")
    reveal(now, in: app)
    now.tap()
    XCTAssertTrue(backedUp.waitForExistence(timeout: 30), "the screen stays after Back up now")
  }

  func testPauseShowsPausedStopsBackUpNowAndSurvivesARelaunch() {
    var app = openBackup(Self.full)
    XCTAssertTrue(element(app, "backup.count.backedUp").waitForExistence(timeout: 30))
    let pause = element(app, "backup.pause")
    reveal(pause, in: app)
    pause.tap()
    XCTAssertTrue(element(app, "backup.resume").waitForExistence(timeout: 10))
    let status = element(app, "backup.paused")
    reveal(status, in: app)
    XCTAssertTrue(status.exists, "the status says Paused")
    let now = element(app, "backup.now")
    reveal(now, in: app)
    XCTAssertFalse(now.isEnabled, "Back up now does not start while paused")
    app.terminate()

    app = openBackup(Self.full, reset: false)
    XCTAssertTrue(element(app, "backup.paused").waitForExistence(timeout: 30), "paused after a restart")
    let resume = element(app, "backup.resume")
    reveal(resume, in: app)
    resume.tap()
    XCTAssertTrue(element(app, "backup.pause").waitForExistence(timeout: 10))
    XCTAssertFalse(element(app, "backup.paused").exists)
    // Ended at once: the resumed state is with the system as soon as it is set.
    app.terminate()

    app = openBackup(Self.full, reset: false)
    XCTAssertTrue(element(app, "backup.left").waitForExistence(timeout: 30), "the counts")
    XCTAssertFalse(element(app, "backup.paused").exists, "still resumed after a restart")
  }

  func testWaitingOpensTheFilesLeftToBackUp() {
    let app = openBackup(Self.full)
    let waiting = element(app, "backup.count.waiting")
    XCTAssertTrue(waiting.waitForExistence(timeout: 30))
    XCTAssertTrue(element(app, "backup.left").exists, "what is left and how big")
    waiting.tap()
    XCTAssertTrue(
      element(app, "backup.left.row").waitForExistence(timeout: 10) || element(app, "backup.left.empty").exists)
  }

  func testLimitedAccessSaysSo() {
    let app = openBackup(Self.full + ["-stub-photos", "limited"])
    XCTAssertTrue(element(app, "backup.limited").waitForExistence(timeout: 30))
  }

  func testTheAlbumPickerKeepsTheChoiceAcrossARelaunch() {
    var app = openBackup(Self.full)
    let scope = element(app, "backup.scope")
    XCTAssertTrue(scope.waitForExistence(timeout: 30))
    scope.tap()
    let trips = element(app, "album.row.stub-album-trips")
    XCTAssertTrue(trips.waitForExistence(timeout: 10))
    trips.tap()
    XCTAssertTrue(trips.isSelected, "the chosen album is marked")
    XCTAssertFalse(element(app, "album.all").isSelected)
    element(app, "album.review").tap()
    let start = element(app, "album.start")
    XCTAssertTrue(start.waitForExistence(timeout: 10), "the question before the choice is kept")
    start.tap()
    XCTAssertTrue(element(app, "album.review").waitForExistence(timeout: 10))
    app.terminate()

    app = openBackup(Self.full, reset: false)
    let again = element(app, "backup.scope")
    XCTAssertTrue(again.waitForExistence(timeout: 30))
    again.tap()
    XCTAssertTrue(element(app, "album.row.stub-album-trips").waitForExistence(timeout: 10))
    XCTAssertTrue(element(app, "album.row.stub-album-trips").isSelected)
  }
}

/// The stub launch of the Backup tests and screenshots.
enum BackupStub {
  static let full = ["-stub", "full", "-stub-start", "tabs"]
}

extension CropwrightUITestCase {
  /// Starts the app in stub mode on the Backup tab.
  func openBackup(_ arguments: [String], reset: Bool = true) -> XCUIApplication {
    let app = launch(arguments, reset: reset)
    let tab = app.tabBars.buttons["Backup"]
    XCTAssertTrue(tab.waitForExistence(timeout: 15), "the Backup tab")
    tab.tap()
    let selected = XCTNSPredicateExpectation(predicate: NSPredicate(format: "isSelected == true"), object: tab)
    XCTAssertEqual(
      XCTWaiter().wait(for: [selected], timeout: 10), .completed, "the Backup tab is selected after the tap")
    return app
  }

  /// Follows a link far down the Backup tab. The list is lazy and how many rows stand above the link varies with what
  /// the status card says, so the link may not be in the tree at all: wait for the status card, then scroll to it.
  func followBackupLink(_ identifier: String, in app: XCUIApplication) {
    expectShown(element(app, "status.last"), "the Backup tab has loaded", timeout: 40)
    let link = element(app, identifier)
    reveal(link, in: app)
    link.tap()
  }
}
