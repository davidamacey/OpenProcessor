import XCTest

/// More acts for `scripts/gate_e2e.sh`: a transfer cut in the middle, access to chosen photos only, and playing a clip.
@MainActor
final class PhoneGateMediaSteps: PhoneGateCase {
  /// Presses Back up now, says when files are on their way (`sending` in `OP_GATE_SIGNALS`), waits until the server is
  /// gone (`gone` there), writes what still waits, and ends the app.
  func testLoseTheServerWhileSending() throws {
    let signals = URL(fileURLWithPath: environment["OP_GATE_SIGNALS"] ?? "", isDirectory: true)
    let app = open("Backup")
    pressBackUpNow(in: app)
    let activity = element(app, "backup.activity")
    let sends = XCTNSPredicateExpectation(
      predicate: NSPredicate(format: "exists == true AND label BEGINSWITH 'Backing up '"), object: activity)
    expect(XCTWaiter().wait(for: [sends], timeout: 300) == .completed, "Backing up N of M")
    let said = activity.label
    try Data(said.utf8).write(to: signals.appendingPathComponent("sending"))
    let gone = signals.appendingPathComponent("gone").path
    for _ in 0..<600 where !FileManager.default.fileExists(atPath: gone) {
      usleep(500_000)
    }
    expect(FileManager.default.fileExists(atPath: gone), "the server to be gone")
    sleep(10)
    shoot()
    write(counts(app).merging(["sending": said]) { $1 })
    app.terminate()
  }

  /// Allows the app one photo and one video in the system's own picker; what it can see is then backed up by itself.
  func testShowTheAppOnePhotoAndOneVideo() {
    let app = open("Backup")
    let allow = element(app, "backup.allow")
    expect(allow.waitForExistence(timeout: 30), "the app asks for the photos")
    allow.tap()
    answer(["Limit Access…", "Limit Access...", "Select Photos…", "Select Photos..."])
    for kind in ["Photo", "Video"] {
      let choice = inThePicker(app, NSPredicate(format: "label BEGINSWITH %@", kind + ","), of: .image)
      expect(choice != nil, "a \(kind) in the picker")
      choice?.tap()
    }
    let done = inThePicker(app, NSPredicate(format: "label IN {'Done', 'Add', 'Allow'}"), of: .button)
    expect(done != nil, "the picker's Done")
    done?.tap()
    let left = element(app, "backup.left")
    expect(left.waitForExistence(timeout: 120), "the counts")
    let ended = XCTNSPredicateExpectation(
      predicate: NSPredicate(format: "label == 'Everything is backed up'"), object: left)
    expect(XCTWaiter().wait(for: [ended], timeout: 600) == .completed, left.label)
    write(counts(app))
    reveal(element(app, "backup.limited"), in: app)
    shoot()
  }

  /// The system's photo picker belongs to the app or to the system's screen, by the iOS version.
  private func inThePicker(
    _ app: XCUIApplication, _ wanted: NSPredicate, of kind: XCUIElement.ElementType
  ) -> XCUIElement? {
    for _ in 0..<15 {
      for owner in [app, springboard] {
        let found = owner.descendants(matching: kind).matching(wanted).firstMatch
        if found.exists && found.isHittable { return found }
      }
      sleep(2)
    }
    return nil
  }

  /// Opens the photo `OP_GATE_PHOTO` and plays it (`OP_GATE_KIND`: video or live). A player that cannot read its file
  /// stands still, so what counts is that the picture moves.
  func testPlay() {
    let app = open("Photos")
    let tile = element(app, "tile." + (environment["OP_GATE_PHOTO"] ?? ""))
    expect(app.collectionViews["browse.grid"].cells.firstMatch.waitForExistence(timeout: 60), "the timeline")
    let play = element(app, environment["OP_GATE_KIND"] == "live" ? "viewer.live" : "viewer.play")
    // Until the library has settled what is covered the viewer offers no Play; it asks when the photo is opened.
    for _ in 0..<15 {
      reveal(tile, in: app)
      tile.tap()
      if play.waitForExistence(timeout: 20) { break }
      element(app, "viewer.close").tap()
    }
    expect(play.exists, "Play")
    play.tap()
    expect(element(app, "viewer.stop").waitForExistence(timeout: 120), "the player")
    var frames: Set<Data> = []
    let until = Date(timeIntervalSinceNow: 5)
    while Date() < until, let frame = pictureBesideTheControls() { frames.insert(frame) }
    shoot()
    write(["frames": frames.count])
    // The player's own controls fade over the picture once: a few different frames, never many.
    expect(frames.count >= 6, "the picture moves (\(frames.count) different frames)")
  }

  /// A part of the picture left of the middle, where the player draws no button.
  private func pictureBesideTheControls() -> Data? {
    guard let whole = XCUIScreen.main.screenshot().image.cgImage else { return nil }
    let (width, height) = (CGFloat(whole.width), CGFloat(whole.height))
    let part = CGRect(x: width * 0.04, y: height * 0.44, width: width * 0.16, height: height * 0.12)
    return whole.cropping(to: part).flatMap { UIImage(cgImage: $0).pngData() }
  }
}
