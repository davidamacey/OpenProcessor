import XCTest

@MainActor
final class ConnectFlowTests: CropwrightUITestCase {
  func testBadAddressShowsTheServedRefusal() {
    let app = launch(["-stub", "refusing"])
    enterAddress(app)
    app.buttons["connect.check"].tap()
    let error = app.staticTexts["connect.error"]
    XCTAssertTrue(error.waitForExistence(timeout: 15))
    XCTAssertFalse(error.label.isEmpty)
    XCTAssertFalse(error.label.contains("for example"), "the app's own hint, not the server's sentence")
  }

  func testNonsenseAddressGetsTheAppsOwnHint() {
    let app = launch(["-stub", "full"])
    let field = app.textFields["connect.address"]
    XCTAssertTrue(field.waitForExistence(timeout: 15))
    field.tap()
    field.typeText("not an address")
    app.buttons["connect.check"].tap()
    XCTAssertTrue(app.staticTexts["connect.error"].waitForExistence(timeout: 10))
    XCTAssertTrue(app.staticTexts["connect.error"].label.contains("address"))
  }

  func testOfflineServerShowsFailureAndRetry() {
    let app = launch(["-stub", "offline"])
    enterAddress(app)
    app.buttons["connect.check"].tap()
    XCTAssertTrue(app.staticTexts["connect.error"].waitForExistence(timeout: 15))
    XCTAssertTrue(app.buttons["connect.retry"].exists)
  }

  func testSignInLibraryChoiceAndRegistrationReachTheTabs() {
    let app = launch(["-stub", "full"])
    enterAddress(app)
    app.buttons["connect.check"].tap()
    let signIn = app.buttons["connect.signin"]
    XCTAssertTrue(signIn.waitForExistence(timeout: 15))
    signIn.tap()
    let family = app.buttons["library.row.family"]
    XCTAssertTrue(family.waitForExistence(timeout: 15), "the library list")
    family.tap()
    for tab in ["Photos", "Albums", "Backup", "Settings"] {
      XCTAssertTrue(app.tabBars.buttons[tab].waitForExistence(timeout: 15), tab)
    }
  }

  func testAChosenLibraryIsKeptWhenTheAppIsEndedAtOnce() {
    var app = launch(["-stub", "full", "-stub-start", "library"])
    let family = app.buttons["library.row.family"]
    XCTAssertTrue(family.waitForExistence(timeout: 15), "the library list")
    family.tap()
    XCTAssertTrue(app.tabBars.buttons["Backup"].waitForExistence(timeout: 15), "the tabs")
    app.terminate()

    app = launch(["-stub", "full"], reset: false)
    XCTAssertTrue(app.tabBars.buttons["Backup"].waitForExistence(timeout: 15), "the tabs, with no question")
  }

  func testLibraryStatesAreAllReachable() {
    var app = launch(["-stub", "empty", "-stub-start", "library"])
    XCTAssertTrue(app.staticTexts["library.empty"].waitForExistence(timeout: 15), "empty")
    app.terminate()

    app = launch(["-stub", "refusing", "-stub-stage", "libraries", "-stub-start", "library"])
    XCTAssertTrue(app.staticTexts["library.error"].waitForExistence(timeout: 15), "failed")
    app.terminate()

    app = launch(["-stub", "full", "-stub-start", "library", "-stub-delay", "6"])
    XCTAssertTrue(app.descendants(matching: .any)["library.loading"].waitForExistence(timeout: 5), "loading")
    XCTAssertTrue(app.buttons["library.row.family"].waitForExistence(timeout: 20), "full")
  }

  func testRegistrationRefusedShowsTheServedSentenceAndWaysOut() {
    let app = launch(["-stub", "refusing", "-stub-stage", "register", "-stub-start", "library"])
    let family = app.buttons["library.row.family"]
    XCTAssertTrue(family.waitForExistence(timeout: 15))
    family.tap()
    let error = app.staticTexts["register.error"]
    XCTAssertTrue(error.waitForExistence(timeout: 15))
    XCTAssertFalse(error.label.isEmpty)
    XCTAssertTrue(app.buttons["register.retry"].exists)
    XCTAssertTrue(app.buttons["register.other"].exists)
  }
}
