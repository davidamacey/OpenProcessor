import Foundation
import OPPhoneCore

/// What the connect flow leans on: the device's id, stub mode's start, opening the core and the words for a failure.
extension AppModel {
  /// What the model is leaving, while it does.
  enum Leaving: Equatable {
    case signingOut, changingLibrary
  }

  var deviceID: String {
    if let held = environment.secrets.read(SecretAccount.deviceID) { return held }
    let made = UUID().uuidString.lowercased()
    try? environment.secrets.write(made, account: SecretAccount.deviceID)
    return made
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
    case .Cancelled: return String(localized: "Cancelled.")
    case .Gone: return String(localized: "This photo is no longer in this iPhone's copy of the library.")
    case .Failed(let message): return message
    }
  }

  static func refusalLines(_ status: AuthStatus) -> String {
    let lines = status.offerLines.joined(separator: "\n")
    return lines.isEmpty ? String(localized: "This server does not offer sign-in yet.") : lines
  }
}
