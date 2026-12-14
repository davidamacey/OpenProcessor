import Foundation
import OPPhoneCore
import Testing

@testable import Cropwright

/// Joining by approval on the signed-in computer: the QR code's `pairing`, the confirm step, the claim bound to
/// the PKCE challenge, and the RFC 8628 polling answers.
@MainActor @Suite struct PairingTests {
  private static let code = "Xk3v9QzR7mA2pL5tYwB8nC4dFhJ6sUeG"
  private static let scan = #"{"server_url": "https://photos.example.org", "library": "family", "pairing": "\#(code)"}"#

  private static func refused(_ code: String, _ sentence: String = "Served sentence.") -> Result<String, Error> {
    .failure(PhoneError.Refused(status: 400, code: code, message: sentence))
  }

  @Test func theQRCodeMayCarryAPairingCode() {
    #expect(ConnectPayload.parse(Self.scan)?.pairing == Self.code)
    #expect(ConnectPayload.parse(#"{"server_url": "https://photos.example.org"}"#)?.pairing == nil)
  }

  @Test(arguments: ["short", "has spaces in it, so it is no code", "emoji-in-a-code-\u{1F600}-padding-padding"])
  func aMalformedPairingIsTheBrowserPathNotAnError(code: String) {
    let payload = ConnectPayload.parse(#"{"server_url": "https://photos.example.org", "pairing": "\#(code)"}"#)
    #expect(payload?.server.host == "photos.example.org")
    #expect(payload?.pairing == nil)
  }

  @Test func aPairingIsPreviewedAndConfirmedBeforeAnythingIsSent() async {
    let rig = ModelRig()
    await rig.model.useScanned(Self.scan)
    #expect(rig.model.connect == .confirm(FakeDirectory.pairingPreview))
    #expect(rig.directory.claims.isEmpty)
    #expect(rig.directory.polls.isEmpty)
    #expect(rig.secrets.read(SecretAccount.deviceKey) == nil)
  }

  @Test func aCodeWithoutAPairingStaysOnTheBrowserPath() async {
    let rig = ModelRig()
    await rig.model.useScanned(#"{"server_url": "https://photos.example.org", "library": "family"}"#)
    guard case .offered = rig.model.connect else {
      Issue.record("not offered: \(rig.model.connect)")
      return
    }
  }

  @Test func joiningClaimsWithTheChallengeAndPollsWithTheVerifierUntilApproved() async throws {
    let rig = ModelRig()
    rig.directory.tokens = [
      Self.refused("authorization_pending"), Self.refused("authorization_pending"), .success("op_paired_key"),
    ]
    await rig.model.useScanned(Self.scan)
    await rig.model.joinPairing()

    let claim = try #require(rig.directory.claims.first)
    #expect(rig.directory.claims.count == 1)
    #expect(claim.code == Self.code)
    #expect(claim.deviceName == "Test iPhone")
    #expect(rig.directory.polls.count == 3)
    #expect(rig.directory.polls.allSatisfy { $0.code == Self.code })
    // The server binds the key to this challenge: the verifier sent on every poll must hash to it.
    #expect(rig.directory.polls.allSatisfy { PKCE.challenge(for: $0.verifier) == claim.challenge })
    #expect(rig.secrets.read(SecretAccount.deviceKey) == "op_paired_key")
    #expect(rig.defaults.string(forKey: "server_url") == "https://photos.example.org")
    // The code named the library: it lands on it, as after a browser sign-in.
    #expect(rig.model.phase == .ready)
    #expect(rig.model.libraryText == "Family photos")
  }

  @Test func slowDownIsObeyedAndThePollGoesOn() async {
    let rig = ModelRig()
    rig.directory.tokens = [Self.refused("slow_down"), .success("op_paired_key")]
    await rig.model.useScanned(Self.scan)
    await rig.model.joinPairing()
    #expect(rig.directory.polls.count == 2)
    #expect(rig.secrets.read(SecretAccount.deviceKey) == "op_paired_key")
  }

  @Test(arguments: ["access_denied", "expired_token", "device_code_invalid"])
  func anEndingRefusalStopsThePollAndShowsTheServedSentence(refusal: String) async {
    let rig = ModelRig()
    rig.directory.tokens = [Self.refused("authorization_pending"), Self.refused(refusal, "Served: \(refusal)")]
    await rig.model.useScanned(Self.scan)
    await rig.model.joinPairing()
    #expect(rig.model.connect == .failed("Served: \(refusal)"))
    #expect(rig.directory.polls.count == 2)
    #expect(rig.secrets.read(SecretAccount.deviceKey) == nil)
    #expect(rig.model.phase == .connect)
  }

  @Test func aCodeThatIsNotValidShowsTheServedSentenceAndNeverAsksToJoin() async {
    let rig = ModelRig()
    rig.directory.preview = .failure(
      PhoneError.Refused(status: 401, code: "device_code_invalid", message: "That code has run out."))
    await rig.model.useScanned(Self.scan)
    #expect(rig.model.connect == .failed("That code has run out."))
    await rig.model.joinPairing()
    #expect(rig.directory.claims.isEmpty)
  }

  @Test func aRefusedClaimShowsTheServedSentence() async {
    let rig = ModelRig()
    rig.directory.claim = .failure(
      PhoneError.Refused(status: 401, code: "device_code_invalid", message: "Someone else joined first."))
    await rig.model.useScanned(Self.scan)
    await rig.model.joinPairing()
    #expect(rig.model.connect == .failed("Someone else joined first."))
    #expect(rig.directory.polls.isEmpty)
  }

  @Test func aServerThatStaysUnreachableEndsTheWait() async {
    let rig = ModelRig()
    rig.directory.tokens = [.failure(PhoneError.Offline(message: "The network is down."))]
    await rig.model.useScanned(Self.scan)
    await rig.model.joinPairing()
    #expect(rig.model.connect == .failed("The network is down."))
    #expect(rig.directory.polls.count == 5)
  }

  @Test func aBriefOutageDuringTheWaitIsRiddenOut() async {
    let rig = ModelRig()
    rig.directory.tokens = [
      .failure(PhoneError.Offline(message: "The network is down.")), .success("op_paired_key"),
    ]
    await rig.model.useScanned(Self.scan)
    await rig.model.joinPairing()
    #expect(rig.secrets.read(SecretAccount.deviceKey) == "op_paired_key")
  }

  @Test func theWaitEndsWhenTheCodesLifetimeDoes() async {
    let rig = ModelRig(pairingPoll: PairingPoll(interval: 0.01, window: 0.05))
    rig.directory.tokens = [Self.refused("authorization_pending")]
    await rig.model.useScanned(Self.scan)
    await rig.model.joinPairing()
    guard case .failed(let sentence) = rig.model.connect else {
      Issue.record("not failed: \(rig.model.connect)")
      return
    }
    #expect(sentence.contains("ran out"))
  }

  @Test func cancellingWhileWaitingStopsTheCallsAndLeavesNothingBehind() async throws {
    let rig = ModelRig()
    rig.directory.tokens = [Self.refused("authorization_pending")]
    await rig.model.useScanned(Self.scan)
    let waiting = Task { await rig.model.joinPairing() }
    try await Task.sleep(nanoseconds: 80_000_000)
    guard case .awaitingApproval = rig.model.connect else {
      Issue.record("not waiting: \(rig.model.connect)")
      return
    }
    rig.model.cancelPairing()
    await waiting.value
    let seen = rig.directory.polls.count
    try await Task.sleep(nanoseconds: 80_000_000)  // settle: a cancelled pairing polls no more
    #expect(rig.directory.polls.count == seen)
    #expect(rig.model.connect == .empty)
    #expect(rig.model.address.isEmpty)
    #expect(rig.secrets.read(SecretAccount.deviceKey) == nil)
  }

  @Test func cancellingTheConfirmStepSendsNothing() async {
    let rig = ModelRig()
    await rig.model.useScanned(Self.scan)
    rig.model.cancelPairing()
    #expect(rig.model.connect == .empty)
    #expect(rig.directory.claims.isEmpty)
  }

  @Test func signInInsteadTakesTheBrowserPath() async {
    let rig = ModelRig()
    await rig.model.useScanned(Self.scan)
    await rig.model.signInInstead()
    #expect(rig.directory.claims.isEmpty)
    #expect(rig.secrets.read(SecretAccount.deviceKey) == StubLaunch.seededSecret)
    #expect(rig.model.phase == .ready)
  }
}
