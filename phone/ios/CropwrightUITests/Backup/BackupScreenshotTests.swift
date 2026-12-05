import XCTest

/// The Backup screen and the album picker in each state, at the default and the largest text size, in
/// portrait and landscape. Run by `scripts/screens.sh`; the files go to `OP_SHOT_DIR`.
@MainActor
final class BackupScreenshotTests: CropwrightUITestCase {
  private struct Shot {
    let name: String
    let arguments: [String]
    var prepare: @MainActor (CropwrightUITestCase, XCUIApplication) -> Void = { _, _ in }
  }

  private static var shots: [Shot] {
    let full = BackupStub.full
    return [
      Shot(name: "backup-loading", arguments: full + ["-stub-delay", "30"]) { test, app in
        _ = test.element(app, "backup.loading").waitForExistence(timeout: 10)
      },
      Shot(name: "backup-empty", arguments: ["-stub", "empty", "-stub-start", "tabs"]) { test, app in
        _ = test.element(app, "backup.empty").waitForExistence(timeout: 20)
      },
      Shot(name: "backup-access", arguments: full + ["-stub-photos", "undetermined"]) { test, app in
        _ = test.element(app, "backup.allow").waitForExistence(timeout: 15)
      },
      Shot(
        name: "backup-failed",
        arguments: ["-stub", "refusing", "-stub-stage", "register", "-stub-start", "tabs"]
      ) { _, app in
        _ = app.staticTexts["backup.error"].waitForExistence(timeout: 30)
      },
      Shot(name: "backup-full", arguments: full) { test, app in
        _ = test.element(app, "backup.count.backedUp").waitForExistence(timeout: 30)
      },
      Shot(name: "backup-limited", arguments: full + ["-stub-photos", "limited"]) { test, app in
        _ = test.element(app, "backup.limited").waitForExistence(timeout: 30)
      },
      Shot(name: "backup-albums", arguments: full) { test, app in
        let scope = test.element(app, "backup.scope")
        _ = scope.waitForExistence(timeout: 30)
        test.reveal(scope, in: app)
        scope.tap()
        _ = test.element(app, "album.row.stub-album-trips").waitForExistence(timeout: 10)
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

  func testEveryBackupScreenInEveryState() {
    let sizes: [(String, [String])] = [
      ("text-default", []),
      ("text-xxxl", ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXXXL"]),
    ]
    let only = ProcessInfo.processInfo.environment["OP_SHOT_ONLY"] ?? ""
    for (sizeName, sizeArguments) in sizes {
      for shot in Self.shots where only.isEmpty || shot.name.hasPrefix(only) {
        let app = openBackup(shot.arguments + sizeArguments)
        XCUIDevice.shared.orientation = .portrait
        shot.prepare(self, app)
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
