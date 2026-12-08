import XCTest

/// Walks the accessibility tree of every screen of this lane: each control must have a label VoiceOver
/// can read.
@MainActor
final class AccessibilityTests: CropwrightUITestCase {
  private func assertEveryControlIsLabelled(_ app: XCUIApplication, _ screen: String) {
    let queries: [(String, XCUIElementQuery)] = [
      ("button", app.buttons), ("switch", app.switches), ("text field", app.textFields),
      ("segmented control", app.segmentedControls), ("picker", app.pickerWheels),
    ]
    var seen = 0
    for (kind, query) in queries {
      for element in query.allElementsBoundByIndex {
        // iOS 27 lists the control inside a labelled Toggle row as a switch of its own, without the row's
        // identifier or label; every control the app declares has an identifier.
        if kind == "switch", element.identifier.isEmpty { continue }
        seen += 1
        XCTAssertFalse(
          element.label.trimmingCharacters(in: .whitespaces).isEmpty,
          "\(screen): a \(kind) without a label (id '\(element.identifier)')")
      }
    }
    XCTAssertGreaterThan(seen, 0, "\(screen): no controls found")
  }

  func testConnectScreenControlsHaveLabels() {
    let app = launch(["-stub", "full"])
    XCTAssertTrue(app.textFields["connect.address"].waitForExistence(timeout: 15))
    assertEveryControlIsLabelled(app, "connect")
  }

  func testLibraryScreenControlsHaveLabels() {
    let app = launch(["-stub", "full", "-stub-start", "library"])
    XCTAssertTrue(app.buttons["library.row.family"].waitForExistence(timeout: 15))
    assertEveryControlIsLabelled(app, "library")
  }

  func testTabsAndSettingsControlsHaveLabels() {
    let app = launch(["-stub", "full", "-stub-start", "tabs"])
    XCTAssertTrue(app.tabBars.buttons["Photos"].waitForExistence(timeout: 15))
    assertEveryControlIsLabelled(app, "photos")
    for tab in ["Albums", "Backup"] {
      app.tabBars.buttons[tab].tap()
      assertEveryControlIsLabelled(app, tab.lowercased())
    }
    openSettings(app)
    assertEveryControlIsLabelled(app, "settings")
    app.swipeUp()
    assertEveryControlIsLabelled(app, "settings, lower half")
  }
}
