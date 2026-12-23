import Foundation
import OPPhoneCore

/// What the connect flow leans on: the device's id, stub mode's start, opening the core and the words for a failure.
extension AppModel {
  /// What the model is leaving, while it does.
  enum Leaving: Equatable {
    case signingOut, changingLibrary
  }

  /// The server refused this iPhone's key; in stub mode `-stub-key revoked` stands for that.
  func refusesKey(of controller: BackupController) -> Bool {
    controller.needsReconnect || environment.stub?.keyRevoked == true
  }

  var deviceID: String {
    if let held = environment.secrets.read(SecretAccount.deviceID) { return held }
    let made = environment.stub == nil ? UUID().uuidString.lowercased() : StubLaunch.deviceID
    try? environment.secrets.write(made, account: SecretAccount.deviceID)
    return made
  }

  /// What the alert of a failed sign-out says: why, and what signing out anyway leaves behind.
  var signOutMessage: String? {
    signOutIssue.map {
      let left = String(
        localized: """
          If you sign out anyway, this iPhone's key stays active. You can remove it on your server's Account page \
          under API keys.
          """)
      return $0 + "\n\n" + left
    }
  }

  /// Ends this iPhone's key: by having `library` forget it and, when there is no row to forget (no library chosen,
  /// or it was forgotten already), by the key ending itself. A refusal of the key (401) means it has ended.
  func endKey(library: String?) async throws {
    guard let server, let secret = environment.secrets.read(SecretAccount.deviceKey) else { return }
    do {
      if let library {
        do {
          try await environment.directory.forgetDevice(
            server: server, secret: secret, library: library, deviceID: deviceID, keepKey: false)
          return
        } catch PhoneError.Refused(let status, _, _) where status != 401 {
          // Refused before it ran, or no row here (404; an archived or read-only library answers 409): the key is
          // still to be ended.
        }
      }
      try await environment.directory.revokeOwnKey(server: server, secret: secret)
    } catch PhoneError.Refused(let status, _, _) where status == 401 {
      // Ended already.
    }
  }

  func seedStubStart() {
    guard let stub = environment.stub, stub.start != .connect,
      environment.secrets.read(SecretAccount.deviceKey) == nil
    else { return }
    try? environment.secrets.write(StubLaunch.seededSecret, account: SecretAccount.deviceKey)
    environment.defaults.set(StubLaunch.seededServer, forKey: Stored.server)
    if stub.start == .tabs {
      environment.defaults.set(StubLaunch.seededLibrary, forKey: Stored.library)
      environment.defaults.set("Family photos", forKey: Stored.libraryName)
    }
  }

  func openCore(library: String?, secret: String?) throws -> Core {
    let data = environment.paths.data(for: library).path
    let cache = environment.paths.cache(for: library).path
    if let stub = environment.stub {
      let scenario: StubScenario = (library != nil && stub.stage == .register) ? stub.scenario.core : .full
      return try Core.openStub(dataDir: data, cacheDir: cache, deviceId: deviceID, scenario: scenario)
    }
    guard let server else { throw PhoneError.Failed(message: String(localized: "No server address is held.")) }
    return try Core.open(
      config: CoreConfig(
        dataDir: data, cacheDir: cache, serverUrl: server.absoluteString, library: library ?? "",
        deviceId: deviceID, credential: secret, cacheCapBytes: settings.capBytes,
        serverPin: environment.trust.pin?.base64))
  }

  /// The sentence to show for a failure: the server's own for a refusal, the core's for the rest.
  static func sentence(for error: Error) -> String {
    guard let failure = error as? PhoneError else { return error.localizedDescription }
    switch failure {
    case .Offline(let message): return message
    case .Refused(_, _, let message): return message
    case .Server(let status): return String(localized: "The server failed (\(status)). Try again.")
    case .Cancelled: return String(localized: "Canceled.")
    case .Gone: return String(localized: "This photo is no longer in this iPhone's copy of the library.")
    case .Failed(let message): return message
    }
  }

  static func refusalLines(_ status: AuthStatus) -> String {
    let lines = status.offerLines.joined(separator: "\n")
    return lines.isEmpty ? String(localized: "This server does not offer sign-in yet.") : lines
  }
}
