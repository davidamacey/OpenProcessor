import Foundation
import OPPhoneCore
import Observation

/// The connect flow and what it leaves behind: the server, the device key, the chosen library and the
/// open core. Screens read its state; every server answer reaches it through the core or the directory.
/// There are two ways in: sign in at the server's own page in the system browser, or (when the scanned code
/// carries a pairing) approve this iPhone on the signed-in computer.
@MainActor
@Observable
final class AppModel {
  enum Phase: Equatable {
    case connect, chooseLibrary, registering, ready
  }

  enum ConnectState: Equatable {
    case empty
    case checking
    case failed(String)
    case offered(AuthStatus)
    case signingIn
    /// The scanned code names an account and a library; the person says whether to join.
    case confirm(PairingPreview)
    /// This iPhone asked to join and the computer has not answered yet.
    case awaitingApproval(PairingPreview)
  }

  enum LibrariesState: Equatable {
    case loading
    case failed(String)
    case loaded([Library])
  }

  enum RegistrationState: Equatable {
    case working
    case failed(String)
  }

  /// A sign-out or a change of library under way (waiting for the backup can take a few seconds): the screens say so
  /// and take no further taps.
  private(set) var leaving: Leaving?

  enum Stored {
    static let server = "server_url"
    static let library = "library_slug"
    static let libraryName = "library_name"
  }

  private(set) var phase: Phase = .connect
  var address = ""
  /// Read by the screens; the connect flows (here and in `AppModel+Pairing`) are the only writers.
  var connect: ConnectState = .empty
  private(set) var libraries: LibrariesState = .loading
  private(set) var registration: RegistrationState = .working
  private(set) var libraryName: String?
  var signOutIssue: String?
  var changeLibraryIssue: String?
  private(set) var cacheIssue: String?
  private(set) var core: Core?

  let settings: DeviceSettings
  let environment: AppEnvironment
  var server: URL?
  /// The address a scanned code named: only it keeps the pin the code carried; a typed address is the system's trust.
  var scannedServer: URL?
  var libraryHint: String?
  private var librarySlug: String?
  /// The scanned pairing code, kept from the preview until the pairing ends one way or another.
  var pairingCode: String?
  var pairingTask: Task<Void, Never>?
  private let cancel = CancelToken()
  private let center: BackupCenter

  init(environment: AppEnvironment, center: BackupCenter = .shared) {
    self.environment = environment
    self.center = center
    settings = DeviceSettings(defaults: environment.defaults)
    if environment.stub?.reset == true { forgetEverything() }
    seedStubStart()
    resumeFromStorage()
  }

  // MARK: Stored state

  var serverText: String { server?.absoluteString ?? "" }
  var libraryText: String { libraryName ?? librarySlug ?? "" }

  private func resumeFromStorage() {
    guard let text = environment.defaults.string(forKey: Stored.server), let url = URL(string: text),
      environment.secrets.read(SecretAccount.deviceKey) != nil
    else { return }
    server = url
    address = text
    if let slug = environment.defaults.string(forKey: Stored.library) {
      librarySlug = slug
      libraryName = environment.defaults.string(forKey: Stored.libraryName)
      do {
        core = try openCore(library: slug, secret: environment.secrets.read(SecretAccount.deviceKey))
        attachBackup()
        phase = .ready
      } catch {
        libraries = .failed(Self.sentence(for: error))
        phase = .chooseLibrary
      }
    } else {
      phase = .chooseLibrary
    }
  }

  private func forgetEverything() {
    environment.secrets.remove(SecretAccount.deviceKey)
    environment.secrets.remove(SecretAccount.deviceID)
    for key in [Stored.server, Stored.library, Stored.libraryName] { environment.defaults.removeObject(forKey: key) }
    StatusTracker.forget(in: environment.defaults)
    environment.trust.forget()
    settings.forget()
    environment.paths.removeAll()
  }

  /// Called when the first screen appears: a library step that was left half done starts again.
  func start() async {
    if phase == .chooseLibrary, case .loading = libraries { await loadLibraries() }
  }

  // MARK: Connect

  func checkServer() async {
    guard let url = ServerAddress.normalise(address) else {
      connect = .failed(String(localized: "Enter your server's address, for example https://photos.example.org."))
      return
    }
    connect = .checking
    if url != scannedServer { environment.trust.use(nil) }
    do {
      let status = try await environment.directory.authStatus(server: url)
      server = url
      connect = status.offersSignIn ? .offered(status) : .failed(Self.refusalLines(status))
    } catch {
      connect = .failed(Self.sentence(for: error))
    }
  }

  /// A scanned QR code names the server (and may name the library): check it at once.
  func useScanned(_ text: String) async {
    guard let payload = ConnectPayload.parse(text) else {
      connect = .failed(String(localized: "This code is not a Cropwright server's code."))
      return
    }
    address = payload.server.absoluteString
    libraryHint = payload.library
    scannedServer = payload.server
    environment.trust.use(payload.pin)
    await openScanned(pairing: payload.pairing, server: payload.server)
  }

  func signIn() async {
    guard let server else { return }
    connect = .signingIn
    let proof = PKCE.make()
    let state = PKCE.randomToken(bytes: 16)
    do {
      let result = try await environment.signIn.signIn(
        ConnectRequest(
          server: server, deviceName: environment.deviceName, challenge: proof.challenge, state: state,
          library: libraryHint))
      await environment.pause()
      let connector = try openCore(library: nil, secret: nil)
      let secret = try await connector.exchangeCode(
        code: result.code, codeVerifier: proof.verifier, cancel: cancel)
      try await adopt(secret: secret, server: server)
    } catch SignInFailure.cancelled {
      await checkServer()
    } catch SignInFailure.mismatch {
      connect = .failed(String(localized: "The sign-in answer did not match this request. Try again."))
    } catch {
      connect = .failed(Self.sentence(for: error))
    }
  }

  /// The device key is in hand, by either way in: keep it with the server, then choose a library.
  func adopt(secret: String, server: URL) async throws {
    try environment.secrets.write(secret, account: SecretAccount.deviceKey)
    environment.defaults.set(server.absoluteString, forKey: Stored.server)
    environment.trust.keep()
    try? FileManager.default.removeItem(at: environment.paths.data(for: nil))
    phase = .chooseLibrary
    libraries = .loading
    await loadLibraries()
  }

  // MARK: Library

  func loadLibraries() async {
    guard let server, let secret = environment.secrets.read(SecretAccount.deviceKey) else {
      phase = .connect
      return
    }
    libraries = .loading
    do {
      let found = try await environment.directory.libraries(server: server, secret: secret)
      libraries = .loaded(found)
      if let hint = libraryHint, let match = found.first(where: { $0.slug == hint }) {
        libraryHint = nil
        await choose(match)
      }
    } catch {
      libraries = .failed(Self.sentence(for: error))
    }
  }

  func choose(_ library: Library) async {
    librarySlug = library.slug
    libraryName = library.displayName
    phase = .registering
    registration = .working
    await register()
  }

  func register() async {
    guard let slug = librarySlug else { return }
    registration = .working
    do {
      await environment.pause()
      let opened = try openCore(library: slug, secret: environment.secrets.read(SecretAccount.deviceKey))
      _ = try await opened.serverConfig(cancel: cancel)
      let info = DeviceInfo(
        name: environment.deviceName, platform: .ios, osVersion: environment.osVersion,
        appVersion: environment.appVersion, lastBackupAt: nil, lastError: nil, settings: settings.reported())
      _ = try await opened.backup().reportDevice(info: info, cancel: cancel)
      core = opened
      attachBackup()
      environment.defaults.set(slug, forKey: Stored.library)
      environment.defaults.set(libraryName, forKey: Stored.libraryName)
      phase = .ready
    } catch {
      registration = .failed(Self.sentence(for: error))
    }
  }

  /// Back from a failed registration to the list of libraries.
  func chooseAnotherLibrary() async {
    phase = .chooseLibrary
    await loadLibraries()
  }

  /// The person chose another picture-cache size: the core's cache follows.
  func cacheCapChanged() {
    do {
      try core?.cache().setCapBytes(cap: settings.capBytes)
      cacheIssue = nil
    } catch {
      cacheIssue = Self.sentence(for: error)
    }
  }

  // MARK: Sign out

  /// Ends this iPhone's key at the server (with its row in the library, when it has one), then forgets it here. A
  /// failure leaves the person signed in and says why, because the key would live on. `force` asks nothing of the
  /// server and waits for nothing: the key was refused, or the person signs out anyway. Otherwise the backup is shut
  /// down first, so nothing of it reaches the server afterwards.
  func signOut(force: Bool = false) async {
    guard leaving == nil else { return }
    leaving = .signingOut
    defer { leaving = nil }
    if !force { await center.shutDown() }
    if let server, let slug = librarySlug, let secret = environment.secrets.read(SecretAccount.deviceKey), !force {
      do {
        try await environment.directory.forgetDevice(
          server: server, secret: secret, library: slug, deviceID: deviceID, keepKey: false)
      } catch PhoneError.Refused(let status, _, _) where status == 401 || status == 404 {
        // The server already forgot this device or the key: nothing left to forget there.
      } catch {
        signOutIssue = Self.sentence(for: error)
        resumeBackup()
        return
      }
    }
    core?.setCredential(secret: nil)
    core = nil
    attachBackup()
    forgetEverything()
    server = nil
    librarySlug = nil
    libraryName = nil
    libraryHint = nil
    address = ""
    connect = .empty
    signOutIssue = nil
    phase = .connect
  }

  // periphery:ignore - the Backup tab's "Connect again" button (lane v8-ios-tabs) calls it
  /// The server refused this iPhone's key, so there is nothing to ask of it: sign out here, and connect again.
  func reconnect() async {
    await signOut(force: true)
  }

  /// Settings, Change library: one library at a time, because the core is bound to one. The sign-in and this
  /// iPhone's pairing stay; the old library forgets this iPhone, its queue and files here are cleared (what
  /// it already holds stays there), and the person picks another. A server that cannot be reached leaves
  /// everything as it was and says why, so the old library does not keep listing an iPhone that left. The backup is
  /// shut down before the old library is told, so that no report of it registers this iPhone there again.
  func changeLibrary() async {
    guard leaving == nil, let server, let slug = librarySlug,
      let secret = environment.secrets.read(SecretAccount.deviceKey)
    else { return }
    leaving = .changingLibrary
    await center.shutDown()
    do {
      try await environment.directory.forgetDevice(
        server: server, secret: secret, library: slug, deviceID: deviceID, keepKey: true)
    } catch PhoneError.Refused(let status, _, _) where status == 401 || status == 404 {
      // The server already forgot this device: nothing left to forget there.
    } catch {
      changeLibraryIssue = Self.sentence(for: error)
      resumeBackup()
      leaving = nil
      return
    }
    changeLibraryIssue = nil
    core = nil
    attachBackup()
    try? FileManager.default.removeItem(at: environment.paths.data(for: slug))
    try? FileManager.default.removeItem(at: environment.paths.cache(for: slug))
    try? FileManager.default.removeItem(at: environment.paths.export(for: slug))
    environment.defaults.removeObject(forKey: Stored.library)
    environment.defaults.removeObject(forKey: Stored.libraryName)
    StatusTracker.forget(in: environment.defaults)
    librarySlug = nil
    libraryName = nil
    libraryHint = nil
    phase = .chooseLibrary
    libraries = .loading
    leaving = nil
    await loadLibraries()
  }

  // MARK: Backup

  /// The backup follows the open core (and stops with it at sign-out).
  private func attachBackup() {
    center.attach(core: core, library: librarySlug, environment: environment, settings: settings)
  }

  /// The library could not be left: its backup is built again and takes up what shutting it down cancelled.
  private func resumeBackup() {
    attachBackup()
    if let controller = center.controller { Task { await controller.run(.appOpen) } }
  }
}
