import XCTest

/// The launch arguments of stub mode are documented in `Cropwright/Support/StubLaunch.swift`.
@MainActor
class CropwrightUITestCase: XCTestCase {
  static let address = "photos.example.org"

  override func setUp() async throws {
    continueAfterFailure = false
  }

  /// Starts the app in stub mode; `reset` forgets the device, settings and address first.
  func launch(_ arguments: [String], reset: Bool = true) -> XCUIApplication {
    let app = XCUIApplication()
    app.launchArguments = arguments + (reset ? ["-reset"] : [])
    app.launch()
    return app
  }

  func enterAddress(_ app: XCUIApplication, submit: Bool = false) {
    let field = app.textFields["connect.address"]
    XCTAssertTrue(field.waitForExistence(timeout: 15), "the address field")
    field.tap()
    field.typeText(Self.address + (submit ? "\n" : ""))
  }

  /// Brings a control into view in a long form.
  func reveal(_ element: XCUIElement, in app: XCUIApplication) {
    // A row far down a list may not exist until it is scrolled near (largest text sizes), so scroll first.
    _ = element.waitForExistence(timeout: 3)
    var swipes = 0
    while !(element.exists && element.isHittable) && swipes < 10 {
      app.swipeUp()
      swipes += 1
    }
    XCTAssertTrue(element.exists, "\(element)")
  }

  /// A switch is its whole row; its control is at the trailing edge.
  func flip(_ toggle: XCUIElement) {
    toggle.coordinate(withNormalizedOffset: CGVector(dx: 0.92, dy: 0.5)).tap()
  }

  func openSettings(_ app: XCUIApplication) {
    let tab = app.tabBars.buttons["Settings"]
    XCTAssertTrue(tab.waitForExistence(timeout: 15), "the Settings tab")
    tab.tap()
  }
}

/// A class whose one test walks every screen in every state, at two text sizes and both orientations: it takes
/// minutes by design (about 16 minutes for the space screens on a CI runner), so it asks for the longest allowance
/// the run grants. Any other test keeps the run's default and fails by name when it stalls.
/// https://developer.apple.com/documentation/xctest/xctestcase/executiontimeallowance
@MainActor
class ScreenshotUITestCase: CropwrightUITestCase {
  override func setUp() async throws {
    try await super.setUp()
    executionTimeAllowance = 1800
  }
}
