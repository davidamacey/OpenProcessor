import XCTest

/// The phone held sideways at the largest text size: the least room a screen gets.
@MainActor
final class LandscapeLargeTextUITests: CropwrightUITestCase {
  private let largest = ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXXXL"]

  override func tearDown() async throws {
    XCUIDevice.shared.orientation = .portrait
  }

  func testTheViewerSaysAFailureInFullAboveItsButtons() {
    fillTheStore()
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

  func testAViewerPageIsAsWideAsTheScreenAndItsWordsStayClearOfTheCorners() {
    let app = launch(stubTabs("full"))
    openViewer(app)
    turn(app, to: .landscape)
    let window = app.windows.firstMatch.frame
    XCTAssertEqual(element(app, "viewer.picture").frame.width, window.width, accuracy: 1, "the page's width")
    app.terminate()
    XCUIDevice.shared.orientation = .portrait

    let shared = launch(stubTabs("full"))
    shared.tabBars.buttons["Albums"].tap()
    let row = shared.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'shared.row.'")).firstMatch
    expectShown(row, "the shared album row", timeout: 30)
    reveal(row, in: shared)
    row.tap()
    let tile = shared.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'shared.tile.'")).firstMatch
    expectShown(tile, "the shared album's first photo")
    tile.tap()
    let place = shared.staticTexts["Lisbon, Portugal"]
    expectShown(place, "the caption")
    turn(shared, to: .landscape)
    XCTAssertGreaterThan(place.frame.minX, 50, "the caption lies under the screen's corner")
  }

  func testTheSignOutQuestionCanBeDeclined() {
    let app = launch(BackupStub.full + largest)
    openSettings(app)
    let signOut = app.buttons["settings.signout"]
    reveal(signOut, in: app)
    signOut.tap()
    let question = app.alerts.firstMatch
    expectShown(question, "the question")
    turn(app, to: .landscape)
    // The answers scroll inside the question when they do not all fit.
    let cancel = question.buttons["Cancel"]
    question.buttons["Sign out"].swipeUp(velocity: .slow)
    XCTAssertTrue(question.frame.contains(cancel.frame), "Cancel \(cancel.frame) in the question \(question.frame)")
    cancel.tap()
    XCTAssertTrue(question.waitForNonExistence(timeout: 5), "the question is gone")
    XCTAssertTrue(app.tabBars.firstMatch.exists, "still signed in")
  }
}
