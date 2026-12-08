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

    await rig.model.changeLibrary()

    #expect(rig.directory.forgotten.count == 1, "the old library no longer lists this iPhone")
    #expect(rig.secrets.read(SecretAccount.deviceKey) != nil, "the sign-in is kept")
    #expect(rig.model.phase == .chooseLibrary)
    #expect(rig.model.libraryText.isEmpty)
    #expect(rig.defaults.string(forKey: "library_slug") == nil)
    #expect(!FileManager.default.fileExists(atPath: old.path), "the old library's queue here is cleared")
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

  @Test func choosingAgainRegistersThisIPhoneInTheNewLibrary() async {
    let rig = ModelRig()
    await inLibrary(rig)
    await rig.model.changeLibrary()
    await rig.model.choose(FakeDirectory.library)
    #expect(rig.model.phase == .ready)
    #expect(rig.model.libraryText == "Family photos")
  }
}
