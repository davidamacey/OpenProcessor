import XCTest

/// Takes every screen of this lane in every state, at the default and the largest text size, in portrait
/// and landscape. Run by `scripts/screens.sh` (one run per simulator); the files go to `OP_SHOT_DIR`.
@MainActor
final class ScreenshotTests: ScreenshotUITestCase {
  private struct Shot {
    let name: String
    let arguments: [String]
    var prepare: @MainActor (CropwrightUITestCase, XCUIApplication) -> Void = { _, _ in }
  }

  private static var shots: [Shot] {
    [
      Shot(name: "connect-empty", arguments: ["-stub", "full"]),
      Shot(name: "connect-checking", arguments: ["-stub", "full", "-stub-delay", "30"]) { test, app in
        test.enterAddress(app, submit: true)
      },
      Shot(name: "connect-failed-offline", arguments: ["-stub", "offline"]) { test, app in
        test.enterAddress(app, submit: true)
      },
      Shot(name: "connect-failed-refused", arguments: ["-stub", "refusing"]) { test, app in
        test.enterAddress(app, submit: true)
      },
      Shot(name: "connect-ready", arguments: ["-stub", "full"]) { test, app in
        test.enterAddress(app, submit: true)
      },
      Shot(name: "library-loading", arguments: ["-stub", "full", "-stub-start", "library", "-stub-delay", "30"]),
      Shot(name: "library-empty", arguments: ["-stub", "empty", "-stub-start", "library"]),
      Shot(
        name: "library-failed",
        arguments: ["-stub", "refusing", "-stub-stage", "libraries", "-stub-start", "library"]),
      Shot(name: "library-full", arguments: ["-stub", "full", "-stub-start", "library"]),
      Shot(
        name: "register-working",
        arguments: ["-stub", "full", "-stub-start", "library", "-stub-delay", "6"]
      ) { _, app in
        let row = app.buttons["library.row.family"]
        _ = row.waitForExistence(timeout: 20)
        row.tap()
      },
      Shot(
        name: "register-failed",
        arguments: ["-stub", "refusing", "-stub-stage", "register", "-stub-start", "library"]
      ) { _, app in
        let row = app.buttons["library.row.family"]
        _ = row.waitForExistence(timeout: 20)
        row.tap()
        _ = app.staticTexts["register.error"].waitForExistence(timeout: 15)
      },
      Shot(name: "tab-photos", arguments: ["-stub", "full", "-stub-start", "tabs"]),
      Shot(name: "tab-albums", arguments: ["-stub", "full", "-stub-start", "tabs"]) { _, app in
        app.tabBars.buttons["Albums"].tap()
      },
      Shot(name: "tab-backup", arguments: ["-stub", "full", "-stub-start", "tabs"]) { _, app in
        app.tabBars.buttons["Backup"].tap()
      },
      Shot(name: "settings-top", arguments: ["-stub", "full", "-stub-start", "tabs"]) { test, app in
        test.openSettings(app)
      },
      Shot(name: "settings-bottom", arguments: ["-stub", "full", "-stub-start", "tabs"]) { test, app in
        test.openSettings(app)
        for _ in 0..<4 { app.swipeUp() }
      },
      Shot(name: "settings-signout-dialog", arguments: ["-stub", "full", "-stub-start", "tabs"]) { test, app in
        test.openSettings(app)
        let button = app.buttons["settings.signout"]
        test.reveal(button, in: app)
        button.tap()
        _ = app.sheets.firstMatch.waitForExistence(timeout: 5)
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

  func testEveryScreenInEveryState() {
    let sizes: [(String, [String])] = [
      ("text-default", []),
      ("text-xxxl", ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXXXL"]),
    ]
    let only = ProcessInfo.processInfo.environment["OP_SHOT_ONLY"]
    for (sizeName, sizeArguments) in sizes {
      for shot in Self.shots where only == nil || shot.name.hasPrefix(only ?? "") {
        let app = launch(shot.arguments + sizeArguments)
        XCUIDevice.shared.orientation = .portrait
        _ = app.wait(for: .runningForeground, timeout: 15)
        shot.prepare(self, app)
        // Let the screen settle (a navigation transition, a list filling in).
        _ = app.otherElements.firstMatch.waitForExistence(timeout: 3)
        Thread.sleep(forTimeInterval: 1.0)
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
