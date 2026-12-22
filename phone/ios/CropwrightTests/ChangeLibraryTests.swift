import Foundation
import OPPhoneCore
import Testing

@testable import Cropwright

/// Settings, Change library: the sign-in and this iPhone's pairing stay, the old library forgets this iPhone
/// and its queue here is cleared, and the person picks another library.
@MainActor @Suite struct ChangeLibraryTests {
  private func inLibrary(_ rig: ModelRig) async {
    rig.model.address = "photos.example.org"
    await rig.model.checkServer()
    await rig.model.signIn()
    await rig.model.choose(FakeDirectory.library)
  }

  @Test func theKeyStaysAndTheOldLibraryForgetsThisIPhone() async throws {
    let rig = ModelRig()
    await inLibrary(rig)
    let old = rig.model.environment.paths.data(for: "family")
    try FileManager.default.createDirectory(at: old, withIntermediateDirectories: true)
    let exports = rig.model.environment.paths.export(for: "family")
    try FileManager.default.createDirectory(at: exports, withIntermediateDirectories: true)

    await rig.model.changeLibrary()

    #expect(rig.directory.forgotten.count == 1, "the old library no longer lists this iPhone")
    #expect(rig.secrets.read(SecretAccount.deviceKey) != nil, "the sign-in is kept")
    #expect(rig.model.phase == .chooseLibrary)
    #expect(rig.model.libraryText.isEmpty)
    #expect(rig.defaults.string(forKey: "library_slug") == nil)
    #expect(!FileManager.default.fileExists(atPath: old.path), "the old library's queue here is cleared")
    #expect(!FileManager.default.fileExists(atPath: exports.path), "and the files read for it")
    #expect(rig.model.libraries == .loaded([FakeDirectory.library]))
  }

  @Test func aServerThatCannotBeReachedLeavesTheLibraryAsItWasAndSaysWhy() async {
    let rig = ModelRig()
    await inLibrary(rig)
    rig.directory.forget = .failure(PhoneError.Offline(message: "No route to host."))

    await rig.model.changeLibrary()

    #expect(rig.model.phase == .ready)
    #expect(rig.model.libraryText == "Family photos")
    #expect(rig.model.changeLibraryIssue == "No route to host.")
  }

  @Test func signingOutEndsTheKey() async {
    let rig = ModelRig()
    await inLibrary(rig)
    await rig.model.signOut()
    #expect(rig.directory.revoked == [StubLaunch.seededSecret])
  }

  @Test func nothingLeavesTheOldBackupOnceTheLibraryIsLeft() async throws {
    let rig = ModelRig()
    await inLibrary(rig)
    let old = try #require(rig.center.controller)
    let uploader = try #require(rig.transports.uploaders.last)
    await old.run(.now)
    #expect(uploader.keys.count >= 2, "uploads are in flight")
    let ended = try #require(rig.transports.ends.last)
    let key = try #require(uploader.keys.first)
    var inFlightAtForget: Int?
    rig.directory.onForget = { inFlightAtForget = uploader.keys.count }

    await rig.model.changeLibrary()

    #expect(inFlightAtForget == 0, "the uploads are cancelled before the old library forgets this iPhone")
    let reported = old.tracker.lastReported
    await old.report(CancelToken())
    #expect(old.tracker.lastReported == reported, "no report leaves after the library is left")

    await rig.model.choose(FakeDirectory.library)
    let new = try #require(rig.center.controller)
    ended(key, .accepted)
    try await Task.sleep(for: .milliseconds(200))  // settle: the late answer crosses to the main actor
    #expect(new.transfers == Transfers(), "an upload of the old backup is not counted in the new one")
  }

  @Test func aLibraryThatCouldNotBeLeftBacksUpAgain() async throws {
    let rig = ModelRig()
    await inLibrary(rig)
    rig.directory.forget = .failure(PhoneError.Offline(message: "No route to host."))

    await rig.model.changeLibrary()

    let controller = try #require(rig.center.controller)
    let uploader = try #require(rig.transports.uploaders.last)
    #expect(await eventually { controller.phase == .finished && uploader.keys.count >= 2 }, "it goes on by itself")
  }

  @Test func signingOutFromTheLibraryPickerEndsTheKey() async {
    let rig = ModelRig()
    await inLibrary(rig)
    await rig.model.changeLibrary()

    await rig.model.signOut()

    #expect(rig.directory.revoked == [StubLaunch.seededSecret], "no device row is left, the key still is")
    #expect(rig.model.phase == .connect)
  }

  @Test func signingOutAfterALostAnswerStillEndsTheKey() async {
    let rig = ModelRig()
    await inLibrary(rig)
    // The library forgot this iPhone and kept the key, but the answer never arrived: the next ask finds no row.
    rig.directory.forget = .failure(
      PhoneError.Refused(status: 404, code: "device_not_found", message: "This phone is not registered."))

    await rig.model.signOut()

    #expect(rig.directory.revoked == [StubLaunch.seededSecret])
    #expect(rig.model.phase == .connect)
  }

  @Test func aKeyThatCouldNotBeEndedIsSaidBeforeSigningOut() async {
    let rig = ModelRig()
    await inLibrary(rig)
    await rig.model.changeLibrary()
    rig.directory.revoke = .failure(PhoneError.Offline(message: "No route to host."))

    await rig.model.signOut()

    #expect(rig.model.phase == .chooseLibrary)
    #expect(rig.model.signOutIssue == "No route to host.")
    #expect(rig.secrets.read(SecretAccount.deviceKey) != nil)

    await rig.model.signOut(force: true)
    #expect(rig.model.phase == .connect)
  }

  @Test func aKeyTheServerAlreadyEndedSignsOut() async {
    let rig = ModelRig()
    await inLibrary(rig)
    await rig.model.changeLibrary()
    rig.directory.revoke = .failure(
      PhoneError.Refused(status: 401, code: "credential_refused", message: "This key was revoked."))

    await rig.model.signOut()

    #expect(rig.model.phase == .connect)
    #expect(rig.model.signOutIssue == nil)
  }

  @Test func aLibraryThatRefusesTheForgetStillEndsTheKey() async {
    let rig = ModelRig()
    await inLibrary(rig)
    // An archived or read-only library refuses before the forget runs, so the key is still live.
    rig.directory.forget = .failure(
      PhoneError.Refused(status: 409, code: "project_read_only", message: "This library is read only."))

    await rig.model.signOut()

    #expect(rig.directory.revoked == [StubLaunch.seededSecret])
    #expect(rig.model.phase == .connect)
  }

  @Test func aSignOutThatFailedSaysTheKeyStaysActive() async {
    let rig = ModelRig()
    await inLibrary(rig)
    rig.directory.forget = .failure(PhoneError.Offline(message: "No route to host."))

    await rig.model.signOut()

    #expect(rig.model.signOutMessage?.hasPrefix("No route to host.") == true)
    #expect(rig.model.signOutMessage?.contains("API keys") == true, "where the key can be removed")
  }

  @Test func aLibraryThatRefusesTheForgetIsStillLeftWithTheKey() async throws {
    let rig = ModelRig()
    await inLibrary(rig)
    let old = rig.model.environment.paths.data(for: "family")
    try FileManager.default.createDirectory(at: old, withIntermediateDirectories: true)
    // A library being deleted refuses the forget; its rows go with it.
    rig.directory.forget = .failure(
      PhoneError.Refused(status: 409, code: "project_deleting", message: "This library is being deleted."))

    await rig.model.changeLibrary()

    #expect(rig.model.phase == .chooseLibrary)
    #expect(rig.model.changeLibraryIssue == nil)
    #expect(rig.secrets.read(SecretAccount.deviceKey) != nil, "one key covers all libraries")
    #expect(rig.directory.revoked.isEmpty)
    #expect(!FileManager.default.fileExists(atPath: old.path), "the queue here is cleared")
  }

  /// The row would stay in a library that is still used, and a later Forget of it ends the key for every library.
  @Test(arguments: [
    PhoneError.Refused(status: 403, code: "scope_missing", message: "This key may not do that."),
    PhoneError.Refused(status: 429, code: "rate_limited", message: "Too many requests. Try again in a minute."),
  ])
  func anyOtherRefusalKeepsTheLibraryAndSaysWhy(refusal: PhoneError) async throws {
    let rig = ModelRig()
    await inLibrary(rig)
    rig.directory.forget = .failure(refusal)

    await rig.model.changeLibrary()

    #expect(rig.model.phase == .ready)
    #expect(rig.model.libraryText == "Family photos")
    #expect(rig.model.changeLibraryIssue == AppModel.sentence(for: refusal))
    #expect(rig.model.leaving == nil)
    let controller = try #require(rig.center.controller)
    #expect(await eventually { controller.phase == .finished }, "the backup goes on")
  }

  @Test(arguments: [
    PhoneError.Refused(status: 401, code: "credential_refused", message: "This key was revoked."),
    PhoneError.Refused(status: 404, code: "device_not_found", message: "This phone is not registered."),
  ])
  func aRefusalThatLeavesNoUsableRowStillLeaves(refusal: PhoneError) async {
    let rig = ModelRig()
    await inLibrary(rig)
    rig.directory.forget = .failure(refusal)

    await rig.model.changeLibrary()

    #expect(rig.model.phase == .chooseLibrary)
    #expect(rig.model.changeLibraryIssue == nil)
  }

  private func sayOfTheOldLibrary(_ rig: ModelRig) {
    let tracker = StatusTracker(defaults: rig.defaults)
    tracker.finished(at: Date())
    tracker.failed("The old library was full.")
    rig.defaults.set("Backed up", forKey: "status_state_label")
    rig.defaults.set(Date(), forKey: "status_last_report")
  }

  private func expectNothingSaid(_ rig: ModelRig) {
    let tracker = StatusTracker(defaults: rig.defaults)
    #expect(tracker.lastBackup == nil)
    #expect(tracker.lastError == nil)
    #expect(tracker.stateLabel == nil)
    #expect(tracker.lastReported == nil)
  }

  @Test func changingLibraryForgetsWhatTheStatusCardSaidOfTheOldOne() async {
    let rig = ModelRig()
    await inLibrary(rig)
    sayOfTheOldLibrary(rig)
    await rig.model.changeLibrary()
    expectNothingSaid(rig)
  }

  @Test func signingOutForgetsWhatTheStatusCardSaid() async {
    let rig = ModelRig()
    await inLibrary(rig)
    sayOfTheOldLibrary(rig)
    await rig.model.signOut()
    expectNothingSaid(rig)
  }

  @Test func signingOutAnywayDoesNotWaitForTheBackup() async throws {
    let rig = ModelRig()
    await inLibrary(rig)
    let uploader = try #require(rig.transports.uploaders.last)
    uploader.holdCancel()
    var left = false
    let leaving = Task {
      await rig.model.signOut(force: true)
      left = true
    }
    #expect(await eventually { left })
    #expect(rig.model.phase == .connect)
    uploader.releaseCancel()
    await leaving.value
  }

  @Test func theModelSaysWhatItIsDoingWhileItLeaves() async {
    let rig = ModelRig()
    await inLibrary(rig)
    var during: [AppModel.Leaving?] = []
    rig.directory.onForget = { during.append(rig.model.leaving) }

    await rig.model.changeLibrary()
    await rig.model.choose(FakeDirectory.library)
    await rig.model.signOut()

    #expect(during == [.changingLibrary, .signingOut])
    #expect(rig.model.leaving == nil)
  }

  @Test func aLibraryThatCouldNotBeLeftKeepsItsUploadSession() async throws {
    let rig = ModelRig()
    await inLibrary(rig)
    let before = try #require(rig.center.controller)
    rig.directory.forget = .failure(PhoneError.Offline(message: "No route to host."))

    await rig.model.changeLibrary()

    #expect(rig.transports.uploaders.count == 1, "a second session under one identifier is not made")
    let after = try #require(rig.center.controller)
    #expect(after !== before)
    let ticks = after.libraryTick
    let ended = try #require(rig.transports.ends.last)
    ended(ResourceKey(localRef: "any", kind: .photo), .accepted)
    #expect(await eventually { after.libraryTick > ticks }, "the session tells the backup built again")
  }

  @Test func choosingAgainRegistersThisIPhoneInTheNewLibrary() async {
    let rig = ModelRig()
    await inLibrary(rig)
    await rig.model.changeLibrary()
    await rig.model.choose(FakeDirectory.library)
    #expect(rig.model.phase == .ready)
    #expect(rig.model.libraryText == "Family photos")
  }
}
