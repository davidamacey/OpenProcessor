import Foundation
import struct OPPhoneCore.PairingPreview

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
  private(set) var forgotten: [String] = []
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

  func libraries(server: URL, secret: String) async throws -> [Library] { try libraries.get() }

  func forgetDevice(server: URL, secret: String, library: String, deviceID: String) async throws {
    forgotten.append(deviceID)
    try forget.get()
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

/// A model against the core's stub, a fake directory, and a defaults suite of its own.
@MainActor
final class ModelRig {
  let model: AppModel
  let secrets = MemorySecrets()
  let directory = FakeDirectory()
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
    model = AppModel(environment: environment)
  }

  deinit {
    defaults.removePersistentDomain(forName: suite)
    try? FileManager.default.removeItem(at: folder)
  }
}
