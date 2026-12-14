import XCTest

/// The Backup screen and the album picker in each state, at the default and the largest text size, in
/// portrait and landscape. Run by `scripts/screens.sh` and `scripts/test.sh`; the files go to `OP_SHOT_DIR`.
@MainActor
final class BackupScreenshotTests: ScreenshotUITestCase {
  private struct Shot {
    let name: String
    let arguments: [String]
    var prepare: @MainActor (CropwrightUITestCase, XCUIApplication) -> Void = { _, _ in }
  }

  /// A row far down the screen is not in the accessibility tree until the list is scrolled near it (the largest text
  /// size), so the screen is waited for by its top card and the row is then scrolled to.
  private static func revealWhenLoaded(_ id: String, _ test: CropwrightUITestCase, _ app: XCUIApplication) {
    test.expectShown(test.element(app, "status.last"), "the Backup screen has loaded", timeout: 30)
    test.reveal(test.element(app, id), in: app)
  }

  private static var shots: [Shot] {
    let full = BackupStub.full
    return [
      Shot(name: "backup-loading", arguments: full + ["-stub-delay", "30"]) { test, app in
        test.expectShown(test.element(app, "backup.loading"), "backup.loading", timeout: 10)
      },
      Shot(name: "backup-empty", arguments: ["-stub", "empty", "-stub-start", "tabs"]) { test, app in
        test.expectShown(test.element(app, "backup.empty"), "backup.empty", timeout: 20)
      },
      Shot(name: "backup-access", arguments: full + ["-stub-photos", "undetermined"]) { test, app in
        test.expectShown(test.element(app, "backup.allow"), "backup.allow", timeout: 15)
      },
      Shot(
        name: "backup-failed",
        arguments: ["-stub", "refusing", "-stub-stage", "register", "-stub-start", "tabs"]
      ) { test, app in
        test.expectShown(app.staticTexts["backup.error"], "backup.error", timeout: 30)
      },
      Shot(name: "backup-full", arguments: full) { test, app in
        revealWhenLoaded("backup.count.backedUp", test, app)
      },
      Shot(name: "backup-limited", arguments: full + ["-stub-photos", "limited"]) { test, app in
        revealWhenLoaded("backup.limited", test, app)
      },
      Shot(name: "backup-albums", arguments: full) { test, app in
        revealWhenLoaded("backup.scope", test, app)
        test.element(app, "backup.scope").tap()
        test.expectShown(test.element(app, "album.row.stub-album-trips"), "album.row.stub-album-trips", timeout: 10)
      },
    ]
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
