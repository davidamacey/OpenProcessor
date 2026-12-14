import XCTest

/// The space, deleting and status screens in each state, at the default and the largest text size, in
/// portrait and landscape. Run by `scripts/screens.sh` and `scripts/test.sh`; the files go to `OP_SHOT_DIR`.
@MainActor
final class SpaceScreenshotTests: ScreenshotUITestCase {
  private struct Shot {
    let name: String
    let arguments: [String]
    let link: String
    var prepare: @MainActor (CropwrightUITestCase, XCUIApplication) -> Void = { _, _ in }
  }

  /// The button that frees the space, scrolled into view: at the largest text size it is not in the accessibility tree
  /// until the list is scrolled near it, so the screen is waited for by its count first.
  private static func revealFree(_ test: CropwrightUITestCase, _ app: XCUIApplication) -> XCUIElement {
    test.expectShown(test.element(app, "space.count"), "space.count", timeout: 40)
    let free = test.element(app, "space.free")
    test.reveal(free, in: app)
    return free
  }

  private static var shots: [Shot] {
    let full = BackupStub.full
    return [
      Shot(name: "status-card", arguments: full, link: "") { test, app in
        test.expectShown(test.element(app, "status.last"), "status.last", timeout: 40)
      },
      Shot(name: "space-loading", arguments: full + ["-stub-space", "loading"], link: "space.link") { test, app in
        test.expectShown(test.element(app, "space.loading"), "space.loading", timeout: 10)
      },
      Shot(name: "space-offer", arguments: full, link: "space.link") { test, app in
        test.expectShown(test.element(app, "space.count"), "space.count", timeout: 40)
      },
      Shot(name: "space-confirm", arguments: full, link: "space.link") { test, app in
        let free = Self.revealFree(test, app)
        free.tap()
        test.expectShown(app.buttons["Delete 3 photos"], "the confirmation to delete 3 photos", timeout: 5)
      },
      Shot(name: "space-done", arguments: full, link: "space.link") { test, app in
        let free = Self.revealFree(test, app)
        free.tap()
        app.buttons["Delete 3 photos"].tap()
        test.expectShown(test.element(app, "space.done"), "space.done", timeout: 20)
      },
      Shot(name: "space-empty", arguments: full, link: "space.link") { test, app in
        let free = Self.revealFree(test, app)
        free.tap()
        app.buttons["Delete 3 photos"].tap()
        let again = test.element(app, "space.again")
        test.expectShown(again, "space.again", timeout: 20)
        again.tap()
        test.expectShown(test.element(app, "space.empty"), "space.empty", timeout: 20)
      },
      Shot(name: "space-failed", arguments: full + ["-stub-space", "refusing"], link: "space.link") { test, app in
        test.expectShown(test.element(app, "space.error"), "space.error", timeout: 40)
      },
      Shot(name: "deleting-off", arguments: full, link: "deleting.link") { test, app in
        test.reveal(test.element(app, "deleting.empty"), in: app)
      },
    ]
  }

  func testEverySpaceScreenInEveryState() {
    let sizes: [(String, [String])] = [
      ("text-default", []),
      ("text-xxxl", ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXXXL"]),
    ]
    let only = ProcessInfo.processInfo.environment["OP_SHOT_ONLY"] ?? ""
    for (sizeName, sizeArguments) in sizes {
      for shot in Self.shots where only.isEmpty || shot.name.hasPrefix(only) {
        let app = openBackup(shot.arguments + sizeArguments)
        XCUIDevice.shared.orientation = .portrait
        if !shot.link.isEmpty {
          let link = element(app, shot.link)
          expectShown(element(app, "status.last"), "the Backup screen has loaded", timeout: 40)
          reveal(link, in: app)
          link.tap()
        }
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
