import Foundation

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

  static let library = Library(
    slug: "family", displayName: "Family photos", kind: "library", writable: true, selectable: true)

  func authStatus(server: URL) async throws -> AuthStatus { try status.get() }

  func libraries(server: URL, secret: String) async throws -> [Library] { try libraries.get() }

  func forgetDevice(server: URL, secret: String, library: String, deviceID: String) async throws {
    forgotten.append(deviceID)
    try forget.get()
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

  init() {
    (defaults, suite) = makeDefaults()
    folder = FileManager.default.temporaryDirectory.appendingPathComponent(suite, isDirectory: true)
    let environment = AppEnvironment(
      stub: StubLaunch(arguments: ["-stub", "full"]), defaults: defaults, secrets: secrets,
      trust: ServerTrust(defaults: defaults), directory: directory, signIn: FakeSignIn(),
      paths: AppPaths(
        support: folder.appendingPathComponent("support"), caches: folder.appendingPathComponent("caches")),
      deviceName: "Test iPhone", osVersion: "18.0", appVersion: "0.1.0")
    model = AppModel(environment: environment)
  }

  deinit {
    defaults.removePersistentDomain(forName: suite)
    try? FileManager.default.removeItem(at: folder)
  }
}
