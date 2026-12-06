import XCTest

/// The space, deleting and status screens in each state, at the default and the largest text size, in
/// portrait and landscape. Run by `scripts/screens.sh`; the files go to `OP_SHOT_DIR`.
@MainActor
final class SpaceScreenshotTests: CropwrightUITestCase {
  private struct Shot {
    let name: String
    let arguments: [String]
    let link: String
    var prepare: @MainActor (CropwrightUITestCase, XCUIApplication) -> Void = { _, _ in }
  }

  private static var shots: [Shot] {
    let full = BackupStub.full
    return [
      Shot(name: "status-card", arguments: full, link: "") { test, app in
        _ = test.element(app, "status.last").waitForExistence(timeout: 40)
      },
      Shot(name: "space-loading", arguments: full + ["-stub-space", "loading"], link: "space.link") { test, app in
        _ = test.element(app, "space.loading").waitForExistence(timeout: 10)
      },
      Shot(name: "space-offer", arguments: full, link: "space.link") { test, app in
        _ = test.element(app, "space.count").waitForExistence(timeout: 40)
      },
      Shot(name: "space-confirm", arguments: full, link: "space.link") { test, app in
        let free = test.element(app, "space.free")
        _ = free.waitForExistence(timeout: 40)
        test.reveal(free, in: app)
        free.tap()
        _ = app.buttons["Delete 3 photos"].waitForExistence(timeout: 5)
      },
      Shot(name: "space-done", arguments: full, link: "space.link") { test, app in
        let free = test.element(app, "space.free")
        _ = free.waitForExistence(timeout: 40)
        test.reveal(free, in: app)
        free.tap()
        app.buttons["Delete 3 photos"].tap()
        _ = test.element(app, "space.done").waitForExistence(timeout: 20)
      },
      Shot(name: "space-empty", arguments: full, link: "space.link") { test, app in
        let free = test.element(app, "space.free")
        _ = free.waitForExistence(timeout: 40)
        test.reveal(free, in: app)
        free.tap()
        app.buttons["Delete 3 photos"].tap()
        let again = test.element(app, "space.again")
        _ = again.waitForExistence(timeout: 20)
        again.tap()
        _ = test.element(app, "space.empty").waitForExistence(timeout: 20)
      },
      Shot(name: "space-failed", arguments: full + ["-stub-space", "refusing"], link: "space.link") { test, app in
        _ = test.element(app, "space.error").waitForExistence(timeout: 40)
      },
      Shot(name: "deleting-off", arguments: full, link: "deleting.link") { test, app in
        _ = test.element(app, "deleting.empty").waitForExistence(timeout: 10)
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
          _ = link.waitForExistence(timeout: 40)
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
