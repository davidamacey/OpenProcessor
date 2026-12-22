import XCTest

/// What the gate's acts share: opening the live app on a tab, reading its screen, answering the system and writing
/// down what was seen. A failed act leaves the app's picture and its elements beside its report.
@MainActor
class PhoneGateCase: XCTestCase {
  let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
  var environment: [String: String] { ProcessInfo.processInfo.environment }

  override func setUp() async throws {
    continueAfterFailure = false
  }

  func open(_ tab: String) -> XCUIApplication {
    let app = XCUIApplication()
    app.launch()
    let button = app.tabBars.buttons[tab]
    expect(button.waitForExistence(timeout: 60), "the \(tab) tab")
    button.tap()
    return app
  }

  func element(_ app: XCUIApplication, _ id: String) -> XCUIElement {
    app.descendants(matching: .any).matching(identifier: id).firstMatch
  }

  func reveal(_ element: XCUIElement, in app: XCUIApplication) {
    var swipes = 0
    while !(element.exists && element.isHittable) && swipes < 8 {
      app.swipeUp(velocity: .slow)
      swipes += 1
    }
    expect(element.exists && element.isHittable, "\(element) is not on the screen")
  }

  func number(_ element: XCUIElement) -> Int {
    let words = [element.label, element.value as? String ?? ""].joined(separator: " ")
    return Int(words.replacingOccurrences(of: ",", with: "").split { !$0.isNumber }.last ?? "") ?? -1
  }

  private func question(_ titles: [String]) -> XCUIElement {
    springboard.buttons.matching(NSPredicate(format: "label IN %@", titles)).firstMatch
  }

  /// For a question the system asks on one iOS and not on another; what follows shows whether the change was made.
  func answerIfAsked(_ titles: [String]) {
    let button = question(titles)
    if button.waitForExistence(timeout: 10) { button.tap() }
  }

  func answer(_ titles: [String], timeout: TimeInterval = 30) {
    let button = question(titles)
    expect(button.waitForExistence(timeout: timeout), "the system asks: \(titles)")
    button.tap()
  }

  /// The button of the app's own question. The button that opened it may carry the same words, but has an identifier.
  func confirm(_ pattern: String, in app: XCUIApplication) {
    let button = app.buttons.matching(NSPredicate(format: "label MATCHES %@ AND identifier == ''", pattern)).firstMatch
    expect(button.waitForExistence(timeout: 10), "the question: \(pattern)")
    button.tap()
  }

  func write(_ report: [String: Any]) {
    let path = environment["OP_GATE_OUT"] ?? ""
    let data = try? JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
    XCTAssertNoThrow(try data?.write(to: URL(fileURLWithPath: path)))
  }

  func shoot() {
    let path = (environment["OP_GATE_OUT"] ?? "") + ".png"
    try? XCUIScreen.main.screenshot().pngRepresentation.write(to: URL(fileURLWithPath: path))
  }

  func counts(_ app: XCUIApplication) -> [String: Any] {
    let left = element(app, "backup.left")
    reveal(left, in: app)
    return [
      "left": left.label,
      "backed_up": number(element(app, "backup.count.backedUp")),
      "waiting": number(element(app, "backup.count.waiting")),
      "failed": number(element(app, "backup.count.failed")),
    ]
  }

  /// `XCTAssertTrue` that leaves the app's picture and its elements beside the act's report when it fails.
  func expect(_ held: Bool, _ what: String, file: StaticString = #filePath, line: UInt = #line) {
    guard !held else { return }
    shoot()
    let app = XCUIApplication().state == .notRunning ? springboard : XCUIApplication()
    let path = (environment["OP_GATE_OUT"] ?? "") + ".screen.txt"
    try? app.debugDescription.write(toFile: path, atomically: true, encoding: .utf8)
    XCTFail(what, file: file, line: line)
  }

  /// Back up now stands under the counts in a lazy list, or above them while a failed pass is told.
  func pressBackUpNow(in app: XCUIApplication) {
    expect(element(app, "backup.left").waitForExistence(timeout: 60), "the counts")
    let now = element(app, "backup.now")
    reveal(now, in: app)
    if now.isEnabled { now.tap() }
    app.swipeDown(velocity: .fast)
  }
}
