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

  @Test func choosingAgainRegistersThisIPhoneInTheNewLibrary() async {
    let rig = ModelRig()
    await inLibrary(rig)
    await rig.model.changeLibrary()
    await rig.model.choose(FakeDirectory.library)
    #expect(rig.model.phase == .ready)
    #expect(rig.model.libraryText == "Family photos")
  }
}
