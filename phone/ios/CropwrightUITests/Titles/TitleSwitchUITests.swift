import XCTest

/// The Titles switch in Settings in stub mode (`-stub-title-model ready|not_eligible|not_enabled|not_ready`).
@MainActor
final class TitleSwitchUITests: CropwrightUITestCase {
  private func openTitles(_ model: String) -> (XCUIApplication, XCUIElement) {
    let app = launch(stubTabs("full", ["-stub-title-model", model]))
    openSettings(app)
    let toggle = app.switches["settings.titles"]
    reveal(toggle, in: app)
    return (app, toggle)
  }

  func testADeviceThatCannotWriteTitlesShowsWhyAndShowsTheSwitchOff() {
    let (app, toggle) = openTitles("not_enabled")
    XCTAssertFalse(toggle.isEnabled, "the switch is disabled")
    XCTAssertEqual(toggle.value as? String, "0")
    let reason = element(app, "settings.titles.reason")
    reveal(reason, in: app)
    XCTAssertTrue(reason.label.contains("Apple Intelligence"), "the reason: \(reason.label)")
  }

  func testADeviceThatCanWriteTitlesHasTheSwitchOnAndLetsThePersonTurnItOff() {
    let (app, toggle) = openTitles("ready")
    XCTAssertTrue(toggle.isEnabled, "the switch is enabled")
    XCTAssertEqual(toggle.value as? String, "1", "on until the person turns it off")
    flip(toggle)
    XCTAssertEqual(toggle.value as? String, "0")
    XCTAssertFalse(element(app, "settings.titles.reason").exists, "no reason while it is available")
  }
}
