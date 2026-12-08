import XCTest

/// Every browse screen in every state, at the default and the largest text size, in portrait and landscape.
/// Run by `scripts/screens.sh`; the files go to `OP_SHOT_DIR`. A state with `afterFill` is a second run that
/// finds the library the first one read (so the server can be offline while the photos are still shown).
@MainActor
final class BrowseScreenshotTests: ScreenshotUITestCase {
  private struct Shot {
    let name: String
    let scenario: String
    var extra: [String] = []
    var afterFill = false
    var prepare: @MainActor (CropwrightUITestCase, XCUIApplication) -> Void = { _, _ in }
  }

  private static var shots: [Shot] {
    [
      Shot(name: "timeline-full", scenario: "full"),
      Shot(name: "timeline-loading", scenario: "full", extra: ["-stub-delay", "30"]),
      Shot(name: "timeline-empty", scenario: "empty"),
      Shot(name: "timeline-failed", scenario: "refusing"),
      Shot(name: "timeline-offline", scenario: "offline", afterFill: true),
      Shot(name: "albums-full", scenario: "full") { _, app in app.tabBars.buttons["Albums"].tap() },
      Shot(name: "albums-empty", scenario: "empty") { _, app in app.tabBars.buttons["Albums"].tap() },
      Shot(name: "albums-failed", scenario: "refusing") { _, app in app.tabBars.buttons["Albums"].tap() },
      Shot(name: "favourites-empty", scenario: "full") { test, app in
        app.tabBars.buttons["Albums"].tap()
        app.buttons["albums.favourites"].tap()
        _ = test.element(app, "No favourites yet").waitForExistence(timeout: 15)
      },
      Shot(name: "album-full", scenario: "full") { _, app in
        app.tabBars.buttons["Albums"].tap()
        let row = app.buttons["album.row.0b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa"]
        _ = row.waitForExistence(timeout: 30)
        row.tap()
      },
      Shot(name: "shared-album-full", scenario: "full") { test, app in
        app.tabBars.buttons["Albums"].tap()
        let row = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'shared.row.'")).firstMatch
        _ = row.waitForExistence(timeout: 30)
        test.reveal(row, in: app)
        row.tap()
        _ = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'shared.tile.'")).firstMatch
          .waitForExistence(timeout: 20)
      },
      Shot(name: "shared-viewer-full", scenario: "full") { test, app in
        app.tabBars.buttons["Albums"].tap()
        let row = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'shared.row.'")).firstMatch
        _ = row.waitForExistence(timeout: 30)
        test.reveal(row, in: app)
        row.tap()
        let tile = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'shared.tile.'")).firstMatch
        _ = tile.waitForExistence(timeout: 20)
        tile.tap()
        _ = app.buttons["shared.viewer.close"].waitForExistence(timeout: 15)
      },
      Shot(name: "viewer-full", scenario: "full") { test, app in test.openViewer(app) },
      Shot(name: "viewer-failed", scenario: "offline", afterFill: true) { test, app in test.openViewer(app) },
      Shot(name: "info-full", scenario: "full") { test, app in
        test.openViewer(app)
        app.buttons["viewer.info"].tap()
        _ = app.navigationBars["Info"].waitForExistence(timeout: 15)
      },
      Shot(name: "info-failed", scenario: "offline", afterFill: true) { test, app in
        test.openViewer(app)
        app.buttons["viewer.info"].tap()
        _ = app.navigationBars["Info"].waitForExistence(timeout: 15)
      },
    ]
  }

  private func save(_ app: XCUIApplication, _ name: String) {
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

  func testEveryBrowseScreenInEveryState() throws {
    // Only `scripts/screens.sh` takes the pictures; the ordinary UI run leaves them to it.
    guard ProcessInfo.processInfo.environment["OP_SHOT_DIR"] != nil else { return }
    let sizes: [(String, [String])] = [
      ("text-default", []),
      ("text-xxxl", ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXXXL"]),
    ]
    let only = ProcessInfo.processInfo.environment["OP_SHOT_ONLY"]
    for (sizeName, sizeArguments) in sizes {
      for shot in Self.shots where only == nil || shot.name.hasPrefix(only ?? "") {
        if shot.afterFill { fillTheStore() }
        let app = launch(stubTabs(shot.scenario, shot.extra) + sizeArguments, reset: !shot.afterFill)
        XCUIDevice.shared.orientation = .portrait
        _ = app.wait(for: .runningForeground, timeout: 15)
        shot.prepare(self, app)
        _ = app.otherElements.firstMatch.waitForExistence(timeout: 3)
        Thread.sleep(forTimeInterval: 1.5)
        save(app, "\(shot.name)_\(sizeName)_portrait")
        XCUIDevice.shared.orientation = .landscapeLeft
        Thread.sleep(forTimeInterval: 1.0)
        save(app, "\(shot.name)_\(sizeName)_landscape")
        XCUIDevice.shared.orientation = .portrait
        app.terminate()
      }
    }
  }
}
