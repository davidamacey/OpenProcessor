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

  /// Brings a control into view in a long form: down the list first, then back up for a row that lies above the screen
  /// (a lazy list keeps only the rows near the screen in the accessibility tree).
  func reveal(_ element: XCUIElement, in app: XCUIApplication) {
    // A row far down a list may not exist until it is scrolled near (largest text sizes), so scroll first.
    _ = element.waitForExistence(timeout: 3)
    // A slow swipe leaves the list where the finger lifts; a default one flings it on, and a row measured or tapped
    // while the list still coasts is no longer where it was found.
    let shown = { element.exists && element.isHittable && self.isClearOfTabBar(element, in: app) }
    var swipes = 0
    while !shown() && swipes < 10 {
      app.swipeUp(velocity: .slow)
      swipes += 1
    }
    swipes = 0
    while !shown() && swipes < 10 {
      app.swipeDown(velocity: .slow)
      swipes += 1
    }
    XCTAssertTrue(shown(), "\(element)")
  }

  /// A list draws under the translucent tab bar, and on a short screen (an iPhone 14 Pro) `isHittable` stays true for a
  /// row whose middle lies under the bar, so a tap there lands on the bar: the row must end above the bar's top edge
  /// (`XCUIElement.frame`, https://developer.apple.com/documentation/xctest/xcuielement/frame).
  private func isClearOfTabBar(_ element: XCUIElement, in app: XCUIApplication) -> Bool {
    let bar = app.tabBars.firstMatch
    return !bar.exists || element.frame.maxY <= bar.frame.minY
  }

  /// A switch is its whole row; its control is at the trailing edge. Returns once the switch reports its new value
  /// (an expectation on the value, https://developer.apple.com/documentation/xctest/xctnspredicateexpectation), so a
  /// tap that missed fails here and not after a relaunch.
  func flip(_ toggle: XCUIElement) {
    let was = toggle.value as? String ?? ""
    toggle.coordinate(withNormalizedOffset: CGVector(dx: 0.92, dy: 0.5)).tap()
    let changed = XCTNSPredicateExpectation(predicate: NSPredicate(format: "value != %@", was), object: toggle)
    XCTAssertEqual(XCTWaiter().wait(for: [changed], timeout: 5), .completed, "\(toggle.identifier) did not flip")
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

  /// The first screenshot request of a cold simulator can time out inside XCTest's own screenshot service ("Timed out
  /// while requesting screenshot"), before any assertion of ours. Warm the service once per process, after the app is
  /// in the foreground, and expect only that one infrastructure issue on the warm-up; every other issue still fails.
  /// https://developer.apple.com/documentation/xctest/xcuiapplication/wait(for:timeout:)
  /// https://developer.apple.com/documentation/xctest/xctexpectfailure(_:options:failingblock:)
  private static var screenshotServiceWarm = false

  override func launch(_ arguments: [String], reset: Bool = true) -> XCUIApplication {
    let app = super.launch(arguments, reset: reset)
    XCTAssertTrue(app.wait(for: .runningForeground, timeout: 30), "the app in the foreground")
    if !Self.screenshotServiceWarm {
      Self.screenshotServiceWarm = true
      let options = XCTExpectedFailure.Options()
      options.isStrict = false
      options.issueMatcher = { $0.compactDescription.contains("Timed out while requesting screenshot") }
      XCTExpectFailure("the first screenshot request of a cold simulator may time out", options: options) {
        _ = app.screenshot()
      }
    }
    return app
  }

  /// Attaches the screenshot to the result and, when `OP_SHOT_DIR` is set, writes it there as `<name>.png`.
  func save(_ app: XCUIApplication, _ name: String) {
    let screenshot = app.screenshot()
    let attachment = XCTAttachment(screenshot: screenshot)
    attachment.name = name
    attachment.lifetime = .keepAlways
    add(attachment)
    guard let folder = ProcessInfo.processInfo.environment["OP_SHOT_DIR"] else { return }
    let url = URL(fileURLWithPath: folder, isDirectory: true)
    try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    try? screenshot.pngRepresentation.write(to: url.appendingPathComponent(name + ".png"))
  }
}
