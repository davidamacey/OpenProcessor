import Foundation
import OPPhoneCore
import Testing

@testable import Cropwright

@MainActor @Suite struct AppModelTests {
  private func signedIn(_ rig: ModelRig) async {
    rig.model.address = "photos.example.org"
    await rig.model.checkServer()
    await rig.model.signIn()
  }

  @Test func signInLibraryChoiceAndRegistrationReachTheTabs() async {
    let rig = ModelRig()
    rig.model.address = "photos.example.org"
    await rig.model.checkServer()
    guard case .offered = rig.model.connect else {
      Issue.record("not offered: \(rig.model.connect)")
      return
    }
    await rig.model.signIn()
    #expect(rig.model.phase == .chooseLibrary)
    #expect(rig.model.libraries == .loaded([FakeDirectory.library]))
    #expect(rig.secrets.read(SecretAccount.deviceKey) == StubLaunch.seededSecret)
    await rig.model.choose(FakeDirectory.library)
    #expect(rig.model.phase == .ready)
    #expect(rig.defaults.string(forKey: "library_slug") == "family")
  }

  @Test func aScannedCodeThatNamesTheLibraryLandsOnItAfterSignIn() async {
    let rig = ModelRig()
    await rig.model.useScanned(#"{"server_url": "https://photos.example.org", "library": "family"}"#)
    await rig.model.signIn()
    #expect(rig.model.phase == .ready)
    #expect(rig.model.libraryText == "Family photos")
    #expect(rig.defaults.string(forKey: "library_slug") == "family")
  }

  @Test func aScannedKeyIsHeldForTheSignInAndKeptOnceItSucceeds() async throws {
    let rig = ModelRig()
    let pin = Data(repeating: 7, count: 32).base64EncodedString()
    await rig.model.useScanned(#"{"server_url": "https://10.0.0.5:5185", "library": "family", "pin": "\#(pin)"}"#)
    #expect(rig.model.environment.trust.pin?.base64 == pin)
    #expect(rig.defaults.string(forKey: "server_pin") == nil)
    await rig.model.signIn()
    #expect(rig.defaults.string(forKey: "server_pin") == pin)
  }

  @Test func anAddressTypedAfterAScanUsesTheSystemsTrust() async {
    let rig = ModelRig()
    let pin = Data(repeating: 7, count: 32).base64EncodedString()
    await rig.model.useScanned(#"{"server_url": "https://10.0.0.5:5185", "pin": "\#(pin)"}"#)
    rig.model.address = "photos.example.org"
    await rig.model.checkServer()
    #expect(rig.model.environment.trust.pin == nil)
  }

  @Test func signingOutForgetsTheKey() async {
    let rig = ModelRig()
    let pin = Data(repeating: 7, count: 32).base64EncodedString()
    await rig.model.useScanned(#"{"server_url": "https://10.0.0.5:5185", "library": "family", "pin": "\#(pin)"}"#)
    await rig.model.signIn()
    await rig.model.signOut(force: true)
    #expect(rig.model.environment.trust.pin == nil)
    #expect(rig.defaults.string(forKey: "server_pin") == nil)
  }

  @Test func badAddressIsRefusedBeforeAnyCall() async {
    let rig = ModelRig()
    rig.model.address = "not an address"
    await rig.model.checkServer()
    guard case .failed(let sentence) = rig.model.connect else {
      Issue.record("not failed")
      return
    }
    #expect(!sentence.isEmpty)
  }

  @Test func servedRefusalIsShownAsServed() async {
    let rig = ModelRig()
    rig.directory.status = .failure(PhoneError.Refused(status: 403, code: "credential_refused", message: "Served."))
    rig.model.address = "photos.example.org"
    await rig.model.checkServer()
    #expect(rig.model.connect == .failed("Served."))
  }

  @Test func serverThatOffersNoSignInSaysWhy() async {
    let rig = ModelRig()
    rig.directory.status = .success(
      AuthStatus(setupNeeded: false, methods: [.init(label: "Passkey", offered: false, reason: "Needs HTTPS")]))
    rig.model.address = "photos.example.org"
    await rig.model.checkServer()
    #expect(rig.model.connect == .failed("Passkey: Needs HTTPS"))
  }

  @Test func libraryListThatFailsCanBeAskedAgain() async {
    let rig = ModelRig()
    rig.directory.libraries = .failure(PhoneError.Offline(message: "No route to host."))
    await signedIn(rig)
    #expect(rig.model.libraries == .failed("No route to host."))
    rig.directory.libraries = .success([FakeDirectory.library])
    await rig.model.loadLibraries()
    #expect(rig.model.libraries == .loaded([FakeDirectory.library]))
  }

  @Test func signOutForgetsTheDeviceAndTheKey() async {
    let rig = ModelRig()
    await signedIn(rig)
    await rig.model.choose(FakeDirectory.library)
    await rig.model.signOut()
    #expect(rig.directory.forgotten.count == 1)
    #expect(rig.model.phase == .connect)
    #expect(rig.secrets.read(SecretAccount.deviceKey) == nil)
    #expect(rig.defaults.string(forKey: "library_slug") == nil)
  }

  @Test func signingOutForgetsWhatWasFreed() async {
    let rig = ModelRig()
    await signedIn(rig)
    await rig.model.choose(FakeDirectory.library)
    SpaceLog(defaults: rig.defaults).record(count: 2, bytes: 99)
    await rig.model.signOut()
    #expect(SpaceLog(defaults: rig.defaults).count == 0)
    #expect(SpaceLog(defaults: rig.defaults).bytes == 0)
  }

  @Test func signOutThatCannotReachTheServerKeepsTheDeviceUntilForced() async {
    let rig = ModelRig()
    await signedIn(rig)
    await rig.model.choose(FakeDirectory.library)
    rig.directory.forget = .failure(PhoneError.Offline(message: "No route to host."))
    await rig.model.signOut()
    #expect(rig.model.phase == .ready)
    #expect(rig.model.signOutIssue == "No route to host.")
    await rig.model.signOut(force: true)
    #expect(rig.model.phase == .connect)
  }

  @Test func aStoreThatFailsToOpenAtLaunchSaysWhyOnTheLibraryScreen() async throws {
    let rig = ModelRig()
    await signedIn(rig)
    await rig.model.choose(FakeDirectory.library)
    let store = rig.model.environment.paths.data(for: "family")
    try FileManager.default.removeItem(at: store)
    try Data("not a folder".utf8).write(to: store)

    let again = AppModel(environment: rig.model.environment, center: BackupCenter())
    await again.start()

    #expect(again.phase == .chooseLibrary)
    guard case .failed(let sentence) = again.libraries else {
      Issue.record("the failure was not kept: \(again.libraries)")
      return
    }
    #expect(!sentence.isEmpty)
  }

  @Test func reconnectingSignsOutWithoutAskingTheServerThatRefused() async {
    let rig = ModelRig()
    await signedIn(rig)
    await rig.model.choose(FakeDirectory.library)
    await rig.model.reconnect()
    #expect(rig.model.phase == .connect)
    #expect(rig.secrets.read(SecretAccount.deviceKey) == nil)
    #expect(rig.directory.forgotten.isEmpty)
  }

  @Test func relaunchWithTheKeyAndLibraryStartsOnTheTabs() async {
    let rig = ModelRig()
    await signedIn(rig)
    await rig.model.choose(FakeDirectory.library)
    let again = AppModel(environment: rig.model.environment)
    #expect(again.phase == .ready)
    #expect(again.libraryText == "Family photos")
  }
}
