import Foundation
import OPPhoneCore

/// The stub's directory: the three calls the core does not make, answered by the scenario. A refusal's
/// sentence is the one the core's stub serves for its `credential_refused` code, so the words are served
/// in stub mode too.
final class StubServerDirectory: ServerDirectory {
  private let stub: StubLaunch
  private let sentences: () async -> [String: String]

  init(stub: StubLaunch, sentences: @escaping () async -> [String: String]) {
    self.stub = stub
    self.sentences = sentences
  }

  private func step(_ stage: StubLaunch.Stage) async throws {
    if stub.delay > 0 { try? await Task.sleep(nanoseconds: UInt64(stub.delay * 1_000_000_000)) }
    guard stub.stage == stage else { return }
    switch stub.scenario {
    case .offline:
      throw PhoneError.Offline(message: "The stub server is offline.")
    case .refusing:
      let all = await sentences()
      let sentence = all["credential_refused"] ?? all.sorted { $0.key < $1.key }.first?.value ?? ""
      throw PhoneError.Refused(status: 401, code: "credential_refused", message: sentence)
    case .full, .empty:
      return
    }
  }

  func authStatus(server: URL) async throws -> AuthStatus {
    try await step(.status)
    return AuthStatus(setupNeeded: false, methods: [.init(label: "Password and passkey", offered: true, reason: nil)])
  }

  func libraries(server: URL, secret: String) async throws -> [Library] {
    try await step(.libraries)
    if stub.scenario == .empty { return [] }
    return [
      Library(
        slug: StubLaunch.seededLibrary, displayName: "Family photos", kind: "library", writable: true,
        selectable: true),
      Library(slug: "travel", displayName: "Travel", kind: "library", writable: true, selectable: true),
    ]
  }

  func forgetDevice(server: URL, secret: String, library: String, deviceID: String, keepKey: Bool) async throws {
    try await step(.register)
  }

  func revokeOwnKey(server: URL, secret: String) async throws {
    try await step(.register)
  }

  func pairingPreview(server: URL, code: String) async throws -> PairingPreview {
    try await step(.status)
    return PairingPreview(account: "Anna", library: "Family photos", project: StubLaunch.seededLibrary)
  }

  func pairingClaim(server: URL, code: String, deviceName: String, challenge: String) async throws {
    try await step(.status)
  }

  func pairingToken(server: URL, code: String, verifier: String) async throws -> String {
    try await step(.status)
    return StubLaunch.seededSecret
  }
}

/// Stub sign-in: the system browser is not opened; the code comes back at once.
struct StubWebSignIn: WebSignIn {
  let stub: StubLaunch

  func signIn(_ request: ConnectRequest) async throws -> ConnectResult {
    if stub.delay > 0 { try? await Task.sleep(nanoseconds: UInt64(stub.delay * 1_000_000_000)) }
    return ConnectResult(code: "stub-code", state: request.state)
  }
}
