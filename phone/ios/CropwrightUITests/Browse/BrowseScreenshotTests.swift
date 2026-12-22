import XCTest

/// Every browse screen in every state, at the default and the largest text size, in portrait and landscape.
/// Run by `scripts/screens.sh` and `scripts/test.sh`; the files go to `OP_SHOT_DIR`. A state with `afterFill` is a
/// second run that finds the library the first one read (so the server can be offline while the photos are still
/// shown).
@MainActor
final class BrowseScreenshotTests: ScreenshotUITestCase {
  /// `show` takes the steps that bring the app to the state and returns the element that proves its screen is the one
  /// shown.
  private struct Shot {
    let name: String
    let scenario: String
    var extra: [String] = []
    var afterFill = false
    let show: @MainActor (CropwrightUITestCase, XCUIApplication) -> XCUIElement
  }

  private static func sharedTile(_ app: XCUIApplication) -> XCUIElement {
    app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'shared.tile.'")).firstMatch
  }

  private static func openSharedAlbum(_ test: CropwrightUITestCase, _ app: XCUIApplication) {
    app.tabBars.buttons["Albums"].tap()
    let row = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'shared.row.'")).firstMatch
    test.expectShown(row, "the shared album row", timeout: 30)
    test.reveal(row, in: app)
    row.tap()
  }

  private static var shots: [Shot] {
    [
      Shot(name: "timeline-full", scenario: "full") { _, app in app.collectionViews["browse.grid"] },
      Shot(name: "timeline-loading", scenario: "full", extra: ["-stub-delay", "30"]) { test, app in
        test.element(app, "Reading your library")
      },
      Shot(name: "timeline-empty", scenario: "empty") { test, app in test.element(app, "No photos yet") },
      Shot(name: "timeline-failed", scenario: "refusing") { test, app in test.element(app, "browse.retry") },
      Shot(name: "timeline-offline", scenario: "offline", afterFill: true) { test, app in
        test.element(app, "browse.banner")
      },
      Shot(name: "albums-full", scenario: "full") { test, app in
        app.tabBars.buttons["Albums"].tap()
        return test.element(app, "albums.favourites")
      },
      Shot(name: "albums-empty", scenario: "empty") { test, app in
        app.tabBars.buttons["Albums"].tap()
        return test.element(app, "No albums yet. Albums made in your library appear here.")
      },
      Shot(name: "albums-failed", scenario: "refusing") { test, app in
        app.tabBars.buttons["Albums"].tap()
        return test.element(app, "browse.retry")
      },
      Shot(name: "favourites-empty", scenario: "full") { test, app in
        app.tabBars.buttons["Albums"].tap()
        app.buttons["albums.favourites"].tap()
        return test.element(app, "No favorites yet")
      },
      Shot(name: "album-full", scenario: "full") { test, app in
        app.tabBars.buttons["Albums"].tap()
        let row = app.buttons["album.row.0b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa"]
        test.expectShown(row, "the album row", timeout: 30)
        row.tap()
        return app.collectionViews["browse.grid"]
      },
      Shot(name: "shared-album-full", scenario: "full") { test, app in
        Self.openSharedAlbum(test, app)
        return Self.sharedTile(app)
      },
      Shot(name: "shared-viewer-full", scenario: "full") { test, app in
        Self.openSharedAlbum(test, app)
        let tile = Self.sharedTile(app)
        test.expectShown(tile, "the shared album's first photo", timeout: 20)
        tile.tap()
        return app.buttons["shared.viewer.close"]
      },
      Shot(name: "viewer-full", scenario: "full") { test, app in
        test.openViewer(app)
        return app.buttons["viewer.close"]
      },
      Shot(name: "viewer-failed", scenario: "offline", afterFill: true) { test, app in
        test.openViewer(app)
        return test.element(app, "viewer.cover.failure")
      },
      Shot(name: "info-full", scenario: "full") { test, app in
        test.openViewer(app)
        app.buttons["viewer.info"].tap()
        return app.navigationBars["Info"]
      },
      Shot(name: "info-failed", scenario: "offline", afterFill: true) { test, app in
        test.openViewer(app)
        app.buttons["viewer.info"].tap()
        return app.navigationBars["Info"]
      },
    ]
  }

  func testEveryBrowseScreenInEveryState() throws {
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
        expectShown(shot.show(self, app), "\(shot.name) \(sizeName): its screen is shown", timeout: 30)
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
