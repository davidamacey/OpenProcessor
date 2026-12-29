import XCTest

/// The Backup tab while a backup runs, in stub mode: choosing albums starts a pass that says "Backing up N of M",
/// a refused file is listed as failed with the server's sentence, and the empty state offers Back up now.
/// `-stub-upload-hold <seconds>` keeps each upload in flight that long before the stub server answers,
/// `-stub-upload refusing` makes it refuse each file, and `-stub-scope <album id>` starts with that album chosen.
@MainActor
final class BackupProgressUITests: CropwrightUITestCase {
  func testChoosingAnAlbumStartsABackupThatCountsItsFiles() {
    let app = openBackup(BackupStub.full + ["-stub-scope", "stub-album-trips", "-stub-upload-hold", "12"])
    let activity = element(app, "backup.activity")
    XCTAssertTrue(activity.waitForExistence(timeout: 30), "the pass of the launch")
    XCTAssertTrue(waitForGone(activity, timeout: 60), "the launch pass is settled")

    element(app, "backup.scope").tap()
    let garden = element(app, "album.row.stub-album-garden")
    XCTAssertTrue(garden.waitForExistence(timeout: 10))
    garden.tap()
    confirm(app)
    app.navigationBars.buttons.firstMatch.tap()

    XCTAssertTrue(activity.waitForExistence(timeout: 30), "choosing the album started a pass")
    XCTAssertTrue(activity.label.hasPrefix("Backing up "), activity.label)
    XCTAssertTrue(activity.label.contains(" of "), "N of M: \(activity.label)")
    XCTAssertFalse(element(app, "status.reason").exists, "no 'Waiting for iOS' while files are in flight")
    XCTAssertTrue(waitForGone(activity, timeout: 60), "the backup finished")
  }

  func testPickingAnAlbumAsksFirstCancelSendsNothingAndStartBeginsThePass() {
    let app = openBackup(BackupStub.full + ["-stub-scope", "stub-album-garden", "-stub-upload-hold", "12"])
    let activity = element(app, "backup.activity")
    XCTAssertTrue(activity.waitForExistence(timeout: 30), "the pass of the launch")
    XCTAssertTrue(waitForGone(activity, timeout: 60), "the launch pass is settled")

    element(app, "backup.scope").tap()
    let trips = element(app, "album.row.stub-album-trips")
    XCTAssertTrue(trips.waitForExistence(timeout: 10))
    trips.tap()
    element(app, "album.review").tap()
    let summary = element(app, "album.confirm.summary")
    XCTAssertTrue(summary.waitForExistence(timeout: 10), "the question before anything is sent")
    XCTAssertTrue(summary.label.hasPrefix("3 items"), "Garden (1) and Trips (2): \(summary.label)")
    XCTAssertTrue(summary.label.contains("size unknown"), "a size PhotoKit does not give is not guessed")

    element(app, "album.cancel").tap()
    XCTAssertTrue(waitForGone(summary, timeout: 10))
    XCTAssertFalse(trips.isSelected, "Cancel keeps the old choice")
    XCTAssertTrue(element(app, "album.row.stub-album-garden").isSelected)
    app.navigationBars.buttons.firstMatch.tap()
    XCTAssertFalse(activity.waitForExistence(timeout: 8), "nothing was sent")

    element(app, "backup.scope").tap()
    XCTAssertTrue(trips.waitForExistence(timeout: 10))
    trips.tap()
    confirm(app)
    app.navigationBars.buttons.firstMatch.tap()
    XCTAssertTrue(activity.waitForExistence(timeout: 30), "Start backup began the pass")
  }

  func testARefusedFileIsFailedWithTheServersSentence() {
    let app = openBackup(BackupStub.full + ["-stub-upload", "refusing"])
    let failed = element(app, "backup.count.failed")
    XCTAssertTrue(failed.waitForExistence(timeout: 30))
    let counted = NSPredicate(format: "label CONTAINS '3'")
    expectation(for: counted, evaluatedWith: failed)
    waitForExpectations(timeout: 30)
    failed.tap()
    let row = element(app, "backup.failed.row")
    XCTAssertTrue(row.waitForExistence(timeout: 10))
    XCTAssertTrue(row.label.contains("This photo is not available to phones."), "the served sentence: \(row.label)")
    let kinds = ["Photo, ", "Live Photo video, ", "Video, ", "Edit, "]
    XCTAssertTrue(kinds.contains { row.label.hasPrefix($0) }, "which file it is: \(row.label)")
    XCTAssertTrue(row.label.contains("Tries again at "), "when it is tried again: \(row.label)")
  }

  func testAFailedPassKeepsTheCountsAndBackUpNowOnScreen() {
    let app = openBackup(["-stub", "refusing", "-stub-stage", "register", "-stub-start", "tabs"])
    XCTAssertTrue(element(app, "backup.error").waitForExistence(timeout: 30), "why it stopped")
    XCTAssertTrue(element(app, "backup.count.failed").waitForExistence(timeout: 10), "the counts stay")
    XCTAssertTrue(element(app, "backup.now").exists)
  }

  func testTheWaitingListFollowsTheCountAsFilesGoUp() {
    let app = openBackup(BackupStub.full + ["-stub-upload-hold", "15"])
    XCTAssertTrue(element(app, "backup.activity").waitForExistence(timeout: 30), "the pass of the launch")
    let waiting = element(app, "backup.count.waiting")
    XCTAssertTrue(waiting.waitForExistence(timeout: 30))
    waiting.tap()
    XCTAssertTrue(element(app, "backup.left.row").waitForExistence(timeout: 10), "the files on their way")
    XCTAssertTrue(element(app, "backup.left.empty").waitForExistence(timeout: 60), "they left the list")
  }

  func testAnIPhoneTheServerForgotOffersToConnectAgain() {
    let app = openBackup(BackupStub.full + ["-stub-key", "revoked"])
    let again = element(app, "backup.reconnect")
    XCTAssertTrue(again.waitForExistence(timeout: 30), "a way forward, on the tab itself")
    reveal(again, in: app)
    again.tap()
    XCTAssertTrue(app.textFields["connect.address"].waitForExistence(timeout: 20), "signed out, ready to connect")
  }

  func testAnIPhoneWithNothingListedThatTheServerForgotOffersToConnectAgain() {
    let app = openBackup(["-stub", "empty", "-stub-start", "tabs", "-stub-key", "revoked"])
    XCTAssertTrue(element(app, "backup.reconnect").waitForExistence(timeout: 30), "not only the empty screen")
  }

  func testTheEmptyStateOffersBackUpNow() {
    let app = openBackup(["-stub", "empty", "-stub-start", "tabs"])
    XCTAssertTrue(element(app, "backup.empty").waitForExistence(timeout: 20))
    let now = element(app, "backup.now")
    XCTAssertTrue(now.exists, "Back up now in the empty state")
    XCTAssertTrue(now.isEnabled)
  }

  /// Review the draft choice and start the backup.
  private func confirm(_ app: XCUIApplication) {
    element(app, "album.review").tap()
    let start = element(app, "album.start")
    XCTAssertTrue(start.waitForExistence(timeout: 10), "the confirmation")
    start.tap()
  }

  /// True once the element is gone (an expectation on its existence).
  private func waitForGone(_ element: XCUIElement, timeout: TimeInterval) -> Bool {
    let gone = XCTNSPredicateExpectation(predicate: NSPredicate(format: "exists == false"), object: element)
    return XCTWaiter().wait(for: [gone], timeout: timeout) == .completed
  }
}
