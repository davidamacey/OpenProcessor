import XCTest

/// Takes every screen of this lane in every state, at the default and the largest text size, in portrait
/// and landscape. Run by `scripts/screens.sh` (one run per simulator) and `scripts/test.sh`; the files go to
/// `OP_SHOT_DIR`.
@MainActor
final class ScreenshotTests: ScreenshotUITestCase {
  /// `show` takes the steps that bring the app to the state and returns the element that proves its screen is the one
  /// shown; a picture of another screen fails the state by name.
  private struct Shot {
    let name: String
    let arguments: [String]
    let show: @MainActor (CropwrightUITestCase, XCUIApplication) -> XCUIElement
  }

  private static var shots: [Shot] {
    [
      Shot(name: "connect-empty", arguments: ["-stub", "full"]) { test, app in test.element(app, "connect.empty") },
      Shot(name: "connect-checking", arguments: ["-stub", "full", "-stub-delay", "30"]) { test, app in
        test.enterAddress(app, submit: true)
        return test.element(app, "connect.checking")
      },
      Shot(name: "connect-failed-offline", arguments: ["-stub", "offline"]) { test, app in
        test.enterAddress(app, submit: true)
        return test.element(app, "connect.error")
      },
      Shot(name: "connect-failed-refused", arguments: ["-stub", "refusing"]) { test, app in
        test.enterAddress(app, submit: true)
        return test.element(app, "connect.error")
      },
      Shot(name: "connect-ready", arguments: ["-stub", "full"]) { test, app in
        test.enterAddress(app, submit: true)
        return test.element(app, "connect.ready")
      },
      Shot(
        name: "library-loading", arguments: ["-stub", "full", "-stub-start", "library", "-stub-delay", "30"]
      ) { test, app in test.element(app, "library.loading") },
      Shot(name: "library-empty", arguments: ["-stub", "empty", "-stub-start", "library"]) { test, app in
        test.element(app, "library.empty")
      },
      Shot(
        name: "library-failed", arguments: ["-stub", "refusing", "-stub-stage", "libraries", "-stub-start", "library"]
      ) { test, app in test.element(app, "library.error") },
      Shot(name: "library-full", arguments: ["-stub", "full", "-stub-start", "library"]) { test, app in
        test.element(app, "library.row.family")
      },
      Shot(
        name: "register-working", arguments: ["-stub", "full", "-stub-start", "library", "-stub-delay", "6"]
      ) { test, app in
        let row = app.buttons["library.row.family"]
        test.expectShown(row, "the library row to choose", timeout: 20)
        row.tap()
        return test.element(app, "register.working")
      },
      Shot(
        name: "register-failed", arguments: ["-stub", "refusing", "-stub-stage", "register", "-stub-start", "library"]
      ) { test, app in
        let row = app.buttons["library.row.family"]
        test.expectShown(row, "the library row to choose", timeout: 20)
        row.tap()
        return test.element(app, "register.error")
      },
      Shot(name: "tab-photos", arguments: ["-stub", "full", "-stub-start", "tabs"]) { _, app in
        app.collectionViews["browse.grid"]
      },
      Shot(name: "tab-albums", arguments: ["-stub", "full", "-stub-start", "tabs"]) { test, app in
        app.tabBars.buttons["Albums"].tap()
        return test.element(app, "albums.favourites")
      },
      Shot(name: "tab-backup", arguments: ["-stub", "full", "-stub-start", "tabs"]) { test, app in
        app.tabBars.buttons["Backup"].tap()
        return test.element(app, "status.last")
      },
      Shot(name: "settings-top", arguments: ["-stub", "full", "-stub-start", "tabs"]) { test, app in
        test.openSettings(app)
        return test.element(app, "settings.wifi")
      },
      Shot(name: "settings-bottom", arguments: ["-stub", "full", "-stub-start", "tabs"]) { test, app in
        test.openSettings(app)
        for _ in 0..<4 { app.swipeUp() }
        let signOut = test.element(app, "settings.signout")
        test.reveal(signOut, in: app)
        return signOut
      },
      Shot(name: "settings-signout-dialog", arguments: ["-stub", "full", "-stub-start", "tabs"]) { test, app in
        test.openSettings(app)
        let button = app.buttons["settings.signout"]
        test.reveal(button, in: app)
        button.tap()
        return app.sheets.firstMatch
      },
    ]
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
        expectShown(shot.show(self, app), "\(shot.name) \(sizeName): its screen is shown")
        // Let the screen settle (a navigation transition, a list filling in).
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
