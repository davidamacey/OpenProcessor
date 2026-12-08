import XCTest

/// The free-up-space and delete-sync walk, in one test that runs in two places: in stub mode with the other
/// UI tests (three stub photos), and on the gate's simulator against a live stack (`OP_GATE=1`, started by
/// `scripts/gate_space.sh`), where the app is already signed in and backed up and the system's photo
/// questions are answered. What it did is written as JSON to the file named by `OP_GATE_OUT`.
@MainActor
final class SpaceGateTests: CropwrightUITestCase {
  private var live: Bool { ProcessInfo.processInfo.environment["OP_GATE"] == "1" }

  private var arguments: [String] { live ? [] : BackupStub.full }

  /// The number in an element's label ("Photos, 3"): the last run of digits.
  private func number(_ element: XCUIElement) -> Int {
    Int(element.label.split(whereSeparator: { !$0.isNumber }).last ?? "") ?? 0
  }

  private func answerTheSystem() {
    addUIInterruptionMonitor(withDescription: "Photos asks to delete") { alert in
      for title in ["Delete", "Delete Photos", "Delete Photo", "Allow", "OK"] where alert.buttons[title].exists {
        alert.buttons[title].tap()
        return true
      }
      return false
    }
  }

  func testFreeUpSpaceAndTheDeleteSyncReview() {
    answerTheSystem()
    let app = openBackup(arguments, reset: !live)
    var report: [String: Int] = [:]

    let deleting = element(app, "deleting.link")
    XCTAssertTrue(deleting.waitForExistence(timeout: 60), "the Deleting link")
    reveal(deleting, in: app)
    deleting.tap()
    XCTAssertTrue(element(app, "deleting.switch.up").waitForExistence(timeout: 30))
    report["deleting_shown"] = 1
    app.navigationBars.buttons.firstMatch.tap()

    let space = element(app, "space.link")
    reveal(space, in: app)
    space.tap()
    let offered = element(app, "space.count")
    let nothing = element(app, "space.empty")
    XCTAssertTrue(offered.waitForExistence(timeout: 300) || nothing.exists, "an offer or nothing to free")
    if offered.exists {
      let count = number(offered)
      report["offered"] = count
      let free = element(app, "space.free")
      reveal(free, in: app)
      free.tap()
      let confirm = app.buttons[count == 1 ? "Delete 1 photo" : "Delete \(count) photos"]
      XCTAssertTrue(confirm.waitForExistence(timeout: 5), "the confirmation names the served count")
      confirm.tap()
      app.tap()  // lets the interruption monitor answer the system's own question
      XCTAssertTrue(element(app, "space.done").waitForExistence(timeout: 300))
      report["freed"] = count
    }
    write(report)
  }

  private func write(_ report: [String: Int]) {
    guard let path = ProcessInfo.processInfo.environment["OP_GATE_OUT"],
      let data = try? JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
    else { return }
    try? data.write(to: URL(fileURLWithPath: path))
  }
}
