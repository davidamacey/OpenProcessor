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
    return app
  }

  /// The element with this accessibility identifier, whatever its type.
  func element(_ app: XCUIApplication, _ id: String) -> XCUIElement {
    app.descendants(matching: .any)[id].firstMatch
  }
}
