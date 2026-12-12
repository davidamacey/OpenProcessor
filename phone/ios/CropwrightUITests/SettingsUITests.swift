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
    let confirm = app.sheets.buttons["Sign out"]
    XCTAssertTrue(confirm.waitForExistence(timeout: 5), "the confirmation")
    confirm.tap()
    XCTAssertTrue(app.textFields["connect.address"].waitForExistence(timeout: 15))
  }
}
