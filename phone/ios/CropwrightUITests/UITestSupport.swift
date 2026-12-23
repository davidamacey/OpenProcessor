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
  /// (a lazy list keeps only the rows near the screen in the accessibility tree). Answers whether it had to scroll.
  @discardableResult
  func reveal(_ element: XCUIElement, in app: XCUIApplication) -> Bool {
    // A row far down a list may not exist until it is scrolled near (largest text sizes), so scroll first.
    _ = element.waitForExistence(timeout: 3)
    // A slow swipe leaves the list where the finger lifts; a default one flings it on, and a row measured or tapped
    // while the list still coasts is no longer where it was found.
    let shown = { element.exists && element.isHittable && self.isClearOfTabBar(element, in: app) }
    if shown() { return false }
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
    return true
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

  /// Fails with `what` unless the element appears: the anchor of a state, so a picture of the wrong screen is no pass.
  func expectShown(_ element: XCUIElement, _ what: String, timeout: TimeInterval = 20) {
    XCTAssertTrue(element.waitForExistence(timeout: timeout), what)
  }

  /// Turns the device and waits until the app's window has that shape.
  func turn(_ app: XCUIApplication, to shape: ScreenPicture.Shape) {
    XCUIDevice.shared.orientation = shape == .landscape ? .landscapeLeft : .portrait
    let window = app.windows.firstMatch
    let turned = XCTNSPredicateExpectation(
      predicate: NSPredicate { _, _ in MainActor.assumeIsolated { shape.fits(window.frame.size) } }, object: nil)
    XCTAssertEqual(XCTWaiter().wait(for: [turned], timeout: 10), .completed, "the app did not turn to \(shape)")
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
    // One run names every state whose screen is not the expected one, not just the first.
    continueAfterFailure = true
  }

  override func launch(_ arguments: [String], reset: Bool = true) -> XCUIApplication {
    let app = super.launch(arguments + ["-stub-still"], reset: reset)
    XCTAssertTrue(app.wait(for: .runningForeground, timeout: 30), "the app in the foreground")
    // The first screenshot request of a cold simulator can time out ("Timed out while requesting screenshot") while
    // the app is still drawing its first frames. A query for the window makes XCTest read the app's hierarchy, which it
    // does only once the app is idle, so the request that follows meets a settled app.
    // https://developer.apple.com/documentation/xctest/xcuielement/waitforexistence(timeout:)
    expectShown(app.windows.firstMatch, "the app's window", timeout: 30)
    return app
  }

  /// Two swipes never leave a list at the same point, so a row that had to be scrolled to is then put at a fixed one:
  /// two runs take the same picture.
  @discardableResult
  override func reveal(_ element: XCUIElement, in app: XCUIApplication) -> Bool {
    guard super.reveal(element, in: app) else { return false }
    park(element, in: app)
    return true
  }

  /// Drags the list until the row's top is at two fifths of the screen, or the list is at its end. The finger rests
  /// before it lifts, so the list does not coast. A drag moves the list by its length less the few points the system
  /// needs to tell it from a tap; that share is measured from each drag and added to the next.
  private func park(_ element: XCUIElement, in app: XCUIApplication) {
    let height = app.windows.firstMatch.frame.height
    let target = (height * 0.4).rounded()
    var slack: CGFloat = 10
    var rests: Set<CGFloat> = []
    for _ in 0..<12 {
      let before = element.frame.minY
      let left = target - before
      // Back at a point where it rested before, the list is at its end and goes no nearer.
      guard abs(left) >= 0.1, rests.insert(before.rounded()).inserted else { return }
      // A correction shorter than the slack moves nothing: step away first and come back with a full drag.
      let longest = (height * 0.3).rounded()
      let wanted = abs(left) < 30 ? (left < 0 ? 60 : -60) : max(-longest, min(longest, left))
      let drag = wanted + (wanted < 0 ? -slack : slack)
      // A touch is rounded to a whole pixel at both ends, so it starts on a whole point: the drag is then exact.
      let start = app.coordinate(withNormalizedOffset: .zero)
        .withOffset(CGVector(dx: (app.frame.width / 2).rounded(), dy: ((height - drag) / 2).rounded()))
      start.press(
        forDuration: 0.05, thenDragTo: start.withOffset(CGVector(dx: 0, dy: drag)), withVelocity: .slow,
        thenHoldForDuration: 0.3)
      let moved = element.frame.minY - before
      if abs(moved) < 1 { return }
      slack = abs(drag) - abs(moved)
    }
    XCTFail("\(element) did not come to rest at \(target)")
  }

  /// Saves the state the app shows as `<name>_portrait` and `<name>_landscape`; `settle` is the time a transition or a
  /// list filling in needs before the first.
  func saveBothWays(_ app: XCUIApplication, _ name: String, settle: TimeInterval = 1.0) {
    Thread.sleep(forTimeInterval: settle)
    save(app, name, .portrait)
    turn(app, to: .landscape)
    Thread.sleep(forTimeInterval: 1.0)
    save(app, name, .landscape)
    XCUIDevice.shared.orientation = .portrait
  }

  /// Attaches the picture to the result and writes it to `OP_SHOT_DIR` as `<name>_<shape>.png`. The folder is the
  /// picture's whole purpose (`scripts/test.sh` and `scripts/screens.sh` set it, `scripts/dev/compare_screens.py`
  /// reads it), so a run that has none, or cannot write there, fails; so does a picture that is not the whole screen,
  /// upright, in the shape its name says.
  private func save(_ app: XCUIApplication, _ stem: String, _ shape: ScreenPicture.Shape) {
    let name = "\(stem)_\(shape)"
    let picture = ScreenPicture.take()
    if let fault = picture.fault(expecting: shape, window: app.windows.firstMatch.frame.size) {
      XCTFail("\(name): \(fault)")
    }
    let attachment = XCTAttachment(image: picture.image)
    attachment.name = name
    attachment.lifetime = .keepAlways
    add(attachment)
    guard let folder = ProcessInfo.processInfo.environment["OP_SHOT_DIR"] else {
      XCTFail("OP_SHOT_DIR is not set: the screen walk writes its pictures there (test.sh, screens.sh)")
      return
    }
    let url = URL(fileURLWithPath: folder, isDirectory: true)
    do {
      try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
      try XCTUnwrap(picture.image.pngData()).write(to: url.appendingPathComponent(name + ".png"))
    } catch {
      XCTFail("the picture \(name) could not be written to \(folder): \(error)")
    }
  }
}
