import Foundation
import OPPhoneCore
import UIKit

/// The app's folders: the core's database lives in Application Support (backed up by iOS, excluded
/// from nothing the person would miss), the picture cache in Caches (the system may clear it).
struct AppPaths {
  let support: URL
  let caches: URL

  static func standard() -> AppPaths {
    let files = FileManager.default
    let support = files.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
    let caches = files.urls(for: .cachesDirectory, in: .userDomainMask)[0]
    return AppPaths(
      support: support.appendingPathComponent("Cropwright", isDirectory: true),
      caches: caches.appendingPathComponent("Cropwright", isDirectory: true))
  }

  /// `library` is the slug, or `nil` for the short-lived core that exchanges the connect code.
  func data(for library: String?) -> URL { support.appendingPathComponent(library ?? "connect", isDirectory: true) }
  func cache(for library: String?) -> URL { caches.appendingPathComponent(library ?? "connect", isDirectory: true) }
  /// The files read from the photo library that wait for their upload.
  func export(for library: String) -> URL {
    caches.appendingPathComponent("export", isDirectory: true).appendingPathComponent(library, isDirectory: true)
  }

  func removeAll() {
    try? FileManager.default.removeItem(at: support)
    try? FileManager.default.removeItem(at: caches)
  }
}

struct PairingPoll: Equatable {
  var interval: TimeInterval = 5
  var window: TimeInterval = 330
}

/// Everything the model needs from outside, so a test or stub mode swaps one part.
struct AppEnvironment {
  var stub: StubLaunch?
  var defaults: UserDefaults
  var secrets: SecretStore
  var trust: ServerTrust
  var directory: ServerDirectory
  var signIn: WebSignIn
  var paths: AppPaths
  var deviceName: String
  var osVersion: String
  var appVersion: String
  /// How the app polls for approval (RFC 8628 section 3.5): the seconds between asks, and the seconds after which it
  /// gives up. The server's code lives five minutes; a test shortens both.
  var pairingPoll = PairingPoll()

  static let keychainService = "io.github.davidamacey.cropwright"

  @MainActor
  static func live(arguments: [String] = ProcessInfo.processInfo.arguments) -> AppEnvironment {
    let stub = StubLaunch(arguments: arguments)
    let paths = AppPaths.standard()
    let secrets = KeychainStore(service: keychainService)
    let trust = ServerTrust(defaults: .standard)
    let directory: ServerDirectory
    let signIn: WebSignIn
    if let stub {
      let sentences: () async -> [String: String] = {
        let folder = paths.data(for: "stub-words")
        let cache = paths.cache(for: "stub-words")
        guard
          let core = try? Core.openStub(
            dataDir: folder.path, cacheDir: cache.path, deviceId: "stub-words", scenario: .full),
          let config = try? await core.serverConfig(cancel: CancelToken())
        else { return [:] }
        return config.refusals
      }
      directory = StubServerDirectory(stub: stub, sentences: sentences)
      signIn = StubWebSignIn(stub: stub)
    } else {
      directory = HTTPServerDirectory(trust: trust)
      signIn = SystemBrowserSignIn()
    }
    return AppEnvironment(
      stub: stub, defaults: .standard, secrets: secrets, trust: trust, directory: directory,
      signIn: signIn,
      paths: paths, deviceName: UIDevice.current.name, osVersion: UIDevice.current.systemVersion,
      appVersion: Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0")
  }

  /// Holds the next step of a stubbed flow so its loading state can be looked at.
  func pause() async {
    guard let delay = stub?.delay, delay > 0 else { return }
    try? await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000))
  }
}
