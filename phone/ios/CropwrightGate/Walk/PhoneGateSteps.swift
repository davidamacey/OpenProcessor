import Photos
import XCTest

/// The person with the iPhone, one step per test, for `scripts/gate_e2e.sh` (phone/e2e/ios_gate.py calls them one at a
/// time and asks the server between them). The app runs live and stays connected from step to step. What a step saw
/// is written as JSON to `OP_GATE_OUT`.
@MainActor
final class PhoneGateSteps: PhoneGateCase {
  // MARK: Backup

  func testAllowPhotoAccess() {
    let app = open("Backup")
    let allow = element(app, "backup.allow")
    expect(allow.waitForExistence(timeout: 30), "the app asks for the photos")
    shoot()
    allow.tap()
    answer(["Allow Full Access", "Allow Access to All Photos"])
    expect(element(app, "backup.left").waitForExistence(timeout: 120), "the counts")
  }

  /// Starts a backup and leaves it: the app is ended after `OP_GATE_SECONDS`.
  func testBackUpAndEndTheApp() async throws {
    let app = open("Backup")
    pressBackUpNow(in: app)
    try await Task.sleep(for: .seconds(Int(environment["OP_GATE_SECONDS"] ?? "") ?? 5))
    shoot()
    app.terminate()
  }

  /// Backs up until nothing is left to send.
  func testBackUpToTheEnd() {
    let app = open("Backup")
    pressBackUpNow(in: app)
    let left = element(app, "backup.left")
    let done = XCTNSPredicateExpectation(
      predicate: NSPredicate(format: "label == %@", "Everything is backed up"), object: left)
    let ended = XCTWaiter().wait(for: [done], timeout: 1500) == .completed
    shoot()
    expect(ended, left.label)
  }

  /// Opens the app and presses nothing: it learns by itself that the server finished.
  func testReadTheCounts() {
    let app = open("Backup")
    expect(element(app, "backup.left").waitForExistence(timeout: 60), "the counts")
    let processing = app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'on the server, processing'"))
    let none = XCTNSPredicateExpectation(predicate: NSPredicate(format: "count == 0"), object: processing)
    XCTAssertEqual(XCTWaiter().wait(for: [none], timeout: 300), .completed, "still processing on the phone")
    shoot()
    write(counts(app))
  }

  /// What the Backup tab says after "Back up now" when nothing can be sent.
  func testWhatTheBackupTabSays() async throws {
    let app = open("Backup")
    pressBackUpNow(in: app)
    try await Task.sleep(for: .seconds(20))
    shoot()
    write([
      "reconnect": element(app, "backup.reconnect").exists,
      "words": app.staticTexts.allElementsBoundByIndex.prefix(60).map(\.label),
    ])
  }

  func testPauseSurvivesALaunchAndResumes() {
    var app = open("Backup")
    let pause = element(app, "backup.pause")
    expect(element(app, "backup.left").waitForExistence(timeout: 60), "the counts")
    reveal(pause, in: app)
    pause.tap()
    app.terminate()
    app = open("Backup")
    expect(element(app, "backup.paused").waitForExistence(timeout: 30), "Paused")
    let resume = element(app, "backup.resume")
    reveal(resume, in: app)
    resume.tap()
    expect(element(app, "backup.pause").waitForExistence(timeout: 30), "Pause backup")
    putThePhoneAway()
    app = open("Backup")
    expect(element(app, "backup.left").waitForExistence(timeout: 60), "the counts")
    expect(!element(app, "backup.paused").exists, "still resumed after a launch")
    reveal(element(app, "backup.pause"), in: app)
  }

  // MARK: Browsing

  /// The timeline, an album and a photo; run with the server up, then with it down (`OP_GATE_ALBUM`).
  func testBrowse() {
    let app = open("Photos")
    let photo = app.collectionViews["browse.grid"].cells.firstMatch
    expect(photo.waitForExistence(timeout: 60), "a photo in the timeline")
    photo.tap()
    let close = element(app, "viewer.close")
    expect(close.waitForExistence(timeout: 30), "the viewer")
    XCTAssertFalse(element(app, "viewer.issue").exists, "the photo opened")
    shoot()
    close.tap()
    app.tabBars.buttons["Albums"].tap()
    let album = app.staticTexts[environment["OP_GATE_ALBUM"] ?? ""]
    expect(album.waitForExistence(timeout: 90), "the album")
  }

  func testHeartAPhoto() {
    let app = open("Photos")
    let photo = app.collectionViews["browse.grid"].cells.firstMatch
    expect(photo.waitForExistence(timeout: 60), "a photo in the timeline")
    photo.tap()
    let heart = element(app, "viewer.favourite")
    expect(heart.waitForExistence(timeout: 30), "the heart")
    let before = heart.label
    heart.tap()
    let changed = XCTNSPredicateExpectation(predicate: NSPredicate(format: "label != %@", before), object: heart)
    XCTAssertEqual(XCTWaiter().wait(for: [changed], timeout: 15), .completed)
  }

  // MARK: The Photos library, as the Photos app would change it

  private func oldest(_ count: Int) -> [PHAsset] {
    let options = PHFetchOptions()
    options.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: true)]
    options.predicate = NSPredicate(format: "mediaType == %d", PHAssetMediaType.image.rawValue)
    let found = PHAsset.fetchAssets(with: options)
    return (0..<min(count, found.count)).map(found.object(at:))
  }

  /// The photos, and the files of them a backup sends: a Live Photo is two, an edit and its recipe two more.
  func testCountThePhotos() {
    let sent: Set<PHAssetResourceType> = [
      .photo, .video, .pairedVideo, .fullSizePhoto, .fullSizeVideo, .adjustmentData, .alternatePhoto,
    ]
    var files = 0
    let photos = PHAsset.fetchAssets(with: nil)
    photos.enumerateObjects { photo, _, _ in
      files += Set(PHAssetResource.assetResources(for: photo).map(\.type)).intersection(sent).count
    }
    write(["photos": photos.count, "files": files])
  }

  /// A new simulator holds a few photos of Apple's: the gate counts only its own.
  func testStartWithNoPhotos() async throws {
    async let access = PHPhotoLibrary.requestAuthorization(for: .readWrite)
    let allow = springboard.buttons.matching(identifier: "Allow Full Access").firstMatch
    if allow.waitForExistence(timeout: 15) { allow.tap() }
    let granted = await access
    XCTAssertEqual(granted, .authorized)
    let found = PHAsset.fetchAssets(with: nil)
    let all = (0..<found.count).map(found.object(at:))
    if !all.isEmpty { try await delete(all) }
    XCTAssertEqual(PHAsset.fetchAssets(with: nil).count, 0)
  }

  func testDeleteTheOldestPhotos() async throws {
    try await delete(oldest(Int(environment["OP_GATE_COUNT"] ?? "") ?? 1))
  }

  private func delete(_ victims: [PHAsset]) async throws {
    async let deleted: Void = PHPhotoLibrary.shared().performChanges {
      PHAssetChangeRequest.deleteAssets(victims as NSArray)
    }
    answer(["Delete"])
    try await deleted
  }

  func testHeartTheOldestPhotoInPhotos() async throws {
    let photo = try XCTUnwrap(oldest(1).first)
    async let changed: Void = PHPhotoLibrary.shared().performChanges {
      PHAssetChangeRequest(for: photo).isFavorite = true
    }
    try await changed
  }

  /// Edits the oldest photo the way an editing app does: a new rendering beside the kept original.
  func testEditTheOldestPhoto() async throws {
    let photo = try XCTUnwrap(oldest(1).first)
    let input = try await withCheckedThrowingContinuation { (done: CheckedContinuation<PHContentEditingInput, Error>) in
      photo.requestContentEditingInput(with: nil) { input, info in
        if let input {
          // Handed over once and not touched here again.
          nonisolated(unsafe) let handed = input
          done.resume(returning: handed)
        } else {
          done.resume(throwing: info[PHContentEditingInputErrorKey] as? Error ?? CocoaError(.fileReadUnknown))
        }
      }
    }
    let output = PHContentEditingOutput(contentEditingInput: input)
    output.adjustmentData = PHAdjustmentData(
      formatIdentifier: "io.github.davidamacey.cropwright.gate", formatVersion: "1", data: Data("mirror".utf8))
    let image = try XCTUnwrap(input.fullSizeImageURL.flatMap { UIImage(contentsOfFile: $0.path) })
    let mirrored = UIGraphicsImageRenderer(size: image.size).image { context in
      context.cgContext.translateBy(x: image.size.width, y: 0)
      context.cgContext.scaleBy(x: -1, y: 1)
      image.draw(at: .zero)
    }
    try XCTUnwrap(mirrored.jpegData(compressionQuality: 0.9)).write(to: output.renderedContentURL)
    async let changed: Void = PHPhotoLibrary.shared().performChanges {
      PHAssetChangeRequest(for: photo).contentEditingOutput = output
    }
    answerIfAsked(["Modify"])
    try await changed
  }

  // MARK: Free up space, deletes, leaving

  func testChooseSevenDaysAndBothDeleteSwitches() {
    let app = open("Settings")
    let days = element(app, "settings.freeup")
    reveal(days, in: app)
    days.tap()
    app.buttons["7 days"].firstMatch.tap()
    for id in ["settings.deleteup", "settings.deletedown"] {
      let toggle = element(app, id)
      reveal(toggle, in: app)
      if toggle.value as? String == "0" {
        toggle.coordinate(withNormalizedOffset: CGVector(dx: 0.92, dy: 0.5)).tap()
      }
      XCTAssertEqual(toggle.value as? String, "1", id)
    }
  }

  func testFreeUpSpace() {
    let app = open("Backup")
    let link = element(app, "space.link")
    expect(element(app, "backup.left").waitForExistence(timeout: 60), "the counts")
    reveal(link, in: app)
    link.tap()
    let offered = element(app, "space.count")
    expect(offered.waitForExistence(timeout: 180), "an offer")
    let count = number(offered)
    shoot()
    let free = element(app, "space.free")
    reveal(free, in: app)
    free.tap()
    confirm(count == 1 ? "Delete 1 photo" : "Delete \(count) photos", in: app)
    answer(["Delete"])
    expect(element(app, "space.done").waitForExistence(timeout: 180), "Space freed")
    write(["offered": count])
  }

  private func openDeleting() -> XCUIApplication {
    let app = open("Backup")
    expect(element(app, "backup.left").waitForExistence(timeout: 60), "the counts")
    let link = element(app, "deleting.link")
    reveal(link, in: app)
    link.tap()
    expect(element(app, "deleting.switch.up").waitForExistence(timeout: 30), "the Deleting page")
    return app
  }

  /// "Deleted on this iPhone": to the library's trash, Undo when `OP_GATE_UNDO` is 1.
  func testMoveTheDeletedToTheTrash() {
    let app = openDeleting()
    let trash = element(app, "deleting.trash")
    expect(trash.waitForExistence(timeout: 90), "the photos deleted here are offered")
    trash.tap()
    confirm("Move [0-9]+ photos? to the trash", in: app)
    expect(element(app, "deleting.done").waitForExistence(timeout: 60), "the answer")
    if environment["OP_GATE_UNDO"] == "1" {
      element(app, "deleting.undo").tap()
      let restored = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Restored'")).firstMatch
      expect(restored.waitForExistence(timeout: 60), "Undo says what it restored")
      XCTAssertFalse(trash.exists, "Undo is an answer: the photos are not offered again")
    }
  }

  func testDeleteHereWhatTheLibraryTrashed() {
    let app = openDeleting()
    let offer = element(app, "deleting.delete")
    expect(offer.waitForExistence(timeout: 120), "the photo trashed in the library is offered")
    reveal(offer, in: app)
    offer.tap()
    confirm("Delete [0-9]+ photos?", in: app)
    answer(["Delete"])
    expect(element(app, "deleting.done").waitForExistence(timeout: 60), "the answer")
  }

  func testNothingToReview() {
    expect(element(openDeleting(), "deleting.empty").waitForExistence(timeout: 60), "nothing to review")
  }

  func testChangeLibrary() {
    let app = open("Settings")
    let change = element(app, "settings.changelibrary")
    reveal(change, in: app)
    change.tap()
    element(app, "settings.changelibrary.confirm").tap()
    let row = element(app, "library.row." + (environment["OP_GATE_LIBRARY"] ?? ""))
    let rows = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'library.row.'"))
    expect(rows.firstMatch.waitForExistence(timeout: 90), "the libraries to choose from")
    reveal(row, in: app)
    row.tap()
    expect(app.tabBars.buttons["Backup"].waitForExistence(timeout: 60), "the tabs")
    putThePhoneAway()
  }

  /// The next act installs the app again, which drops what the system has not written to disk yet (it writes a setting a
  /// moment after the app sets it; ending the app alone loses nothing). An act that ends on a changed setting therefore
  /// goes to the Home Screen first.
  /// https://developer.apple.com/documentation/foundation/userdefaults
  private func putThePhoneAway() {
    XCUIDevice.shared.press(.home)
    expect(springboard.wait(for: .runningForeground, timeout: 20), "the Home Screen")
    sleep(5)
  }

  func testConnectAgain() {
    let app = open("Backup")
    pressBackUpNow(in: app)
    let again = element(app, "backup.reconnect")
    expect(again.waitForExistence(timeout: 120), "Connect again")
    again.tap()
    expect(element(app, "connect.scan").waitForExistence(timeout: 60), "the connect screen")
  }

  func testSignOut() {
    let app = open("Settings")
    let out = element(app, "settings.signout")
    reveal(out, in: app)
    out.tap()
    confirm("Sign out", in: app)
    expect(element(app, "connect.scan").waitForExistence(timeout: 90), "the connect screen")
    app.terminate()
    app.launch()
    expect(element(app, "connect.scan").waitForExistence(timeout: 60), "still signed out")
  }
}
