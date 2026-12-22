import Foundation
import class OPPhoneCore.Backup
import struct OPPhoneCore.PairingPreview
import enum OPPhoneCore.PhoneError

@testable import Cropwright

/// A secret store in memory, for tests that are not about the keychain.
final class MemorySecrets: SecretStore {
  private(set) var items: [String: String] = [:]

  func read(_ account: String) -> String? { items[account] }

  func write(_ value: String, account: String) throws { items[account] = value }

  func remove(_ account: String) { items[account] = nil }
}

/// A directory whose answers a test sets.
final class FakeDirectory: ServerDirectory {
  var status: Result<AuthStatus, Error> = .success(
    AuthStatus(setupNeeded: false, methods: [.init(label: "Password", offered: true, reason: nil)]))
  var libraries: Result<[Library], Error> = .success([FakeDirectory.library])
  var forget: Result<Void, Error> = .success(())
  /// What ending the phone's own key, with no device row to forget, answers.
  var revoke: Result<Void, Error> = .success(())
  private(set) var forgotten: [String] = []
  /// The secrets the server ended: a forget revokes the phone's own key, as the server does.
  private(set) var revoked: Set<String> = []
  /// Runs as a forget arrives, so a test can see what the phone had done by then.
  var onForget: () -> Void = {}
  var preview: Result<PairingPreview, Error> = .success(FakeDirectory.pairingPreview)
  var claim: Result<Void, Error> = .success(())
  /// What each poll answers, in order; the last one repeats.
  var tokens: [Result<String, Error>] = [.success("op_paired_key")]
  private(set) var claims: [Claim] = []
  private(set) var polls: [Poll] = []

  struct Claim {
    let code: String
    let deviceName: String
    let challenge: String
  }

  struct Poll {
    let code: String
    let verifier: String
  }

  static let pairingPreview = PairingPreview(account: "Anna", library: "Family photos", project: "family")

  static let library = Library(
    slug: "family", displayName: "Family photos", kind: "library", writable: true, selectable: true)

  func authStatus(server: URL) async throws -> AuthStatus { try status.get() }

  func libraries(server: URL, secret: String) async throws -> [Library] {
    try refuseRevoked(secret)
    return try libraries.get()
  }

  func forgetDevice(server: URL, secret: String, library: String, deviceID: String, keepKey: Bool) async throws {
    onForget()
    try refuseRevoked(secret)
    forgotten.append(deviceID)
    try forget.get()
    if !keepKey { revoked.insert(secret) }
  }

  func revokeOwnKey(server: URL, secret: String) async throws {
    try refuseRevoked(secret)
    try revoke.get()
    revoked.insert(secret)
  }

  private func refuseRevoked(_ secret: String) throws {
    guard !revoked.contains(secret) else {
      throw PhoneError.Refused(status: 401, code: "credential_refused", message: "This key was revoked.")
    }
  }
}

extension FakeDirectory {
  func pairingPreview(server: URL, code: String) async throws -> PairingPreview { try preview.get() }

  func pairingClaim(server: URL, code: String, deviceName: String, challenge: String) async throws {
    claims.append(Claim(code: code, deviceName: deviceName, challenge: challenge))
    try claim.get()
  }

  func pairingToken(server: URL, code: String, verifier: String) async throws -> String {
    polls.append(Poll(code: code, verifier: verifier))
    return try tokens[min(polls.count - 1, tokens.count - 1)].get()
  }
}

struct FakeSignIn: WebSignIn {
  func signIn(_ request: ConnectRequest) async throws -> ConnectResult {
    ConnectResult(code: "one-time-code", state: request.state)
  }
}

/// A defaults suite of its own, emptied when the test is done with it.
func makeDefaults() -> (defaults: UserDefaults, suite: String) {
  let suite = "cropwright.tests." + UUID().uuidString
  let defaults = UserDefaults(suiteName: suite) ?? .standard
  defaults.removePersistentDomain(forName: suite)
  return (defaults, suite)
}

/// The uploaders a model's backup was given, one for each library attached, and how each tells of an ended upload.
@MainActor
final class TransportLog {
  private(set) var uploaders: [FakeUploader] = []
  private(set) var ends: [BackupCenter.UploadEnded] = []

  func make(_ backup: Backup, _ ended: @escaping BackupCenter.UploadEnded) -> (any Uploader, any NetworkWatch) {
    let uploader = FakeUploader(ledger: CoreLedger(backup: backup))
    uploaders.append(uploader)
    ends.append(ended)
    return (uploader, FakePath())
  }
}

/// A model against the core's stub, a fake directory, and a defaults suite and backup of its own.
@MainActor
final class ModelRig {
  let model: AppModel
  let secrets = MemorySecrets()
  let directory = FakeDirectory()
  let transports = TransportLog()
  let center: BackupCenter
  // UserDefaults is thread-safe; only the cleanup in deinit reads it off the main actor.
  nonisolated(unsafe) let defaults: UserDefaults
  private let suite: String
  private let folder: URL

  init(pairingPoll: PairingPoll = PairingPoll(interval: 0.01, window: 5)) {
    (defaults, suite) = makeDefaults()
    folder = FileManager.default.temporaryDirectory.appendingPathComponent(suite, isDirectory: true)
    let environment = AppEnvironment(
      stub: StubLaunch(arguments: ["-stub", "full"]), defaults: defaults, secrets: secrets,
      trust: ServerTrust(defaults: defaults), directory: directory, signIn: FakeSignIn(),
      paths: AppPaths(
        support: folder.appendingPathComponent("support"), caches: folder.appendingPathComponent("caches")),
      deviceName: "Test iPhone", osVersion: "18.0", appVersion: "0.1.0",
      pairingPoll: pairingPoll)
    let transports = transports
    center = BackupCenter(transport: { backup, _, ended in transports.make(backup, ended) })
    model = AppModel(environment: environment, center: center)
  }

  deinit {
    defaults.removePersistentDomain(forName: suite)
    try? FileManager.default.removeItem(at: folder)
  }
}
