import XCTest

@MainActor
final class SettingsUITests: CropwrightUITestCase {
  func testEverySwitchPersistsAcrossARelaunch() {
    var app = launch(["-stub", "full", "-stub-start", "tabs"])
    openSettings(app)
    let flips = ["settings.wifi", "settings.icloud", "settings.deleteup", "settings.deletedown"]
    var before: [String: String] = [:]
    for id in flips {
      let toggle = app.switches[id]
      reveal(toggle, in: app)
      before[id] = toggle.value as? String
      flip(toggle)
    }
    app.terminate()

    app = launch(["-stub", "full", "-stub-start", "tabs"], reset: false)
    openSettings(app)
    let cellular = app.switches["settings.cellular"]
    reveal(cellular, in: app)
    XCTAssertTrue(cellular.isEnabled, "cellular is available once Wi-Fi only is off")
    for id in flips {
      let toggle = app.switches[id]
      reveal(toggle, in: app)
      XCTAssertNotEqual(toggle.value as? String, before[id], "\(id) kept its new value")
    }
  }

  func testSignOutAsksThenReturnsToConnect() {
    let app = launch(["-stub", "full", "-stub-start", "tabs"])
    openSettings(app)
    let signOut = app.buttons["settings.signout"]
    reveal(signOut, in: app)
    signOut.tap()
    // As the release gate finds it: the question's button has no identifier, the row that opened it has one.
    let confirm = app.buttons.matching(NSPredicate(format: "label == 'Sign out' AND identifier == ''")).firstMatch
    XCTAssertTrue(confirm.waitForExistence(timeout: 5), "the confirmation")
    confirm.tap()
    XCTAssertTrue(app.textFields["connect.address"].waitForExistence(timeout: 15))
  }

  func testChangingTheLibraryAsksThenOffersTheLibraries() {
    let app = launch(["-stub", "full", "-stub-start", "tabs"])
    openSettings(app)
    let change = app.buttons["settings.changelibrary"]
    reveal(change, in: app)
    change.tap()
    // The system gives the identifier to the button and to a view inside it.
    let confirm = app.alerts.buttons.matching(identifier: "settings.changelibrary.confirm").firstMatch
    XCTAssertTrue(confirm.waitForExistence(timeout: 5), "the confirmation")
    confirm.tap()
    XCTAssertTrue(app.buttons["library.row.family"].waitForExistence(timeout: 20), "the libraries to choose from")
  }

  func testSigningOutFromTheLibraryListSaysSoWhileItRunsThenReturnsToConnect() {
    let app = launch(["-stub", "full", "-stub-start", "library", "-stub-delay", "3"])
    let signOut = app.buttons["library.signout"]
    XCTAssertTrue(signOut.waitForExistence(timeout: 30), "the library list's way out")
    signOut.tap()
    let progress = app.descendants(matching: .any).matching(identifier: "leaving.progress").firstMatch
    XCTAssertTrue(progress.waitForExistence(timeout: 3), "it says what it is doing")
    XCTAssertTrue(app.textFields["connect.address"].waitForExistence(timeout: 30))
  }
}
