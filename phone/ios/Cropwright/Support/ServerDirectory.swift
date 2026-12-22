import Foundation
import OPPhoneCore

/// The server calls that come before a library is chosen or after the device is forgotten, so the
/// core (which is bound to one library) does not make them: the sign-in methods, the person's
/// libraries, the forgetting of this device, and the three steps of joining by approval on the signed-in
/// computer (RFC 8628 shape: preview, claim, then poll for the key).
protocol ServerDirectory {
  func authStatus(server: URL) async throws -> AuthStatus
  func libraries(server: URL, secret: String) async throws -> [Library]
  /// The library forgets this iPhone, and the server ends its key unless `keepKey` (the phone moves to another
  /// library; only the phone's own key may ask to keep it).
  func forgetDevice(server: URL, secret: String, library: String, deviceID: String, keepKey: Bool) async throws
  /// The device key ends itself, for a phone that has no row left to forget in any library.
  func revokeOwnKey(server: URL, secret: String) async throws
  /// Whose account and which library the scanned pairing code joins.
  func pairingPreview(server: URL, code: String) async throws -> PairingPreview
  /// Ask to join under `deviceName`; `challenge` is the S256 challenge of the verifier kept for `pairingToken`.
  func pairingClaim(server: URL, code: String, deviceName: String, challenge: String) async throws
  /// One poll for the device key's secret. The refusal's code says what to do: `authorization_pending`
  /// (ask again after the interval), `slow_down` (wait longer), or an end (`access_denied`, `expired_token`,
  /// `device_code_invalid`).
  func pairingToken(server: URL, code: String, verifier: String) async throws -> String
}

/// The live implementation over `URLSession`. Failures become the core's `PhoneError`, so the screens
/// have one kind of failure to show.
struct HTTPServerDirectory: ServerDirectory {
  let session: URLSession
  let trust: ServerTrust

  /// A session whose server-trust challenges `trust` answers: by the pinned key when the connect code carried
  /// one, by the system otherwise.
  init(trust: ServerTrust) {
    self.trust = trust
    session = URLSession(
      configuration: .default, delegate: PinnedSessionDelegate(trust: trust), delegateQueue: nil)
  }

  func authStatus(server: URL) async throws -> AuthStatus {
    let data = try await send(request(server, path: "/curation/auth/status", secret: nil))
    return try Self.decode(AuthStatus.self, from: data)
  }

  func libraries(server: URL, secret: String) async throws -> [Library] {
    var found: [Library] = []
    var cursor: String?
    for _ in 0..<20 {
      var query = [URLQueryItem(name: "selectable", value: "true"), URLQueryItem(name: "limit", value: "200")]
      if let cursor { query.append(URLQueryItem(name: "cursor", value: cursor)) }
      let data = try await send(request(server, path: "/curation/projects", query: query, secret: secret))
      let page = try Self.decode(LibraryPage.self, from: data)
      found += page.backupTargets
      guard let next = page.nextCursor else { return found }
      cursor = next
    }
    return found
  }

  /// The forgetting of this device and the pairing calls are the core's (`Directory`), so the wire names and the
  /// refusal codes are the Rust client's in one place; the connect code's pinned key, when it carried one, is its
  /// trust too.
  private func directory(_ server: URL, secret: String? = nil) throws -> Directory {
    try Directory.open(serverUrl: server.absoluteString, credential: secret, serverPin: trust.pin?.base64)
  }

  func forgetDevice(server: URL, secret: String, library: String, deviceID: String, keepKey: Bool) async throws {
    _ = try await directory(server, secret: secret).forgetDevice(
      library: library, deviceId: deviceID, keepKey: keepKey, cancel: CancelToken())
  }

  func revokeOwnKey(server: URL, secret: String) async throws {
    try await directory(server, secret: secret).revokeOwnKey(cancel: CancelToken())
  }

  func pairingPreview(server: URL, code: String) async throws -> PairingPreview {
    try await directory(server).pairingPreview(code: code, cancel: CancelToken())
  }

  func pairingClaim(server: URL, code: String, deviceName: String, challenge: String) async throws {
    try await directory(server).pairingClaim(
      code: code, deviceName: deviceName, platform: .ios, challenge: challenge, cancel: CancelToken())
  }

  func pairingToken(server: URL, code: String, verifier: String) async throws -> String {
    try await directory(server).pairingToken(code: code, codeVerifier: verifier, cancel: CancelToken())
  }

  static func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
    do {
      return try JSONDecoder().decode(type, from: data)
    } catch {
      throw PhoneError.Failed(
        message: String(localized: "The server's answer is not what this app expects: \(error.localizedDescription)"))
    }
  }

  private func request(_ server: URL, path: String, query: [URLQueryItem] = [], secret: String?) throws
    -> URLRequest
  {
    guard var components = URLComponents(url: server, resolvingAgainstBaseURL: false) else {
      throw PhoneError.Failed(message: String(localized: "The server address is not valid."))
    }
    components.path =
      components.path.trimmingCharacters(in: CharacterSet(charactersIn: "/")).isEmpty
      ? path : "/" + components.path.trimmingCharacters(in: CharacterSet(charactersIn: "/")) + path
    components.queryItems = query.isEmpty ? nil : query
    guard let url = components.url else {
      throw PhoneError.Failed(message: String(localized: "The server address is not valid."))
    }
    var request = URLRequest(url: url, timeoutInterval: 20)
    request.setValue("application/json", forHTTPHeaderField: "Accept")
    if let secret { request.setValue("Bearer \(secret)", forHTTPHeaderField: "Authorization") }
    return request
  }

  private func send(_ request: URLRequest) async throws -> Data {
    let data: Data
    let response: URLResponse
    do {
      (data, response) = try await session.data(for: request)
    } catch {
      throw PhoneError.Offline(message: error.localizedDescription)
    }
    guard let http = response as? HTTPURLResponse else {
      throw PhoneError.Failed(message: String(localized: "The server did not answer with HTTP."))
    }
    switch http.statusCode {
    case 200..<300: return data
    case 400..<500: throw Self.refusal(status: http.statusCode, body: data)
    default: throw PhoneError.Server(status: UInt16(http.statusCode))
    }
  }

  /// The server's refusal: `{"detail": {"error": code, "message": sentence}}`, as the core reads it.
  static func refusal(status: Int, body: Data) -> PhoneError {
    struct Detail: Decodable {
      let error: String?
      let message: String?
    }
    struct Envelope: Decodable {
      let detail: Detail?
    }
    let detail = (try? JSONDecoder().decode(Envelope.self, from: body))?.detail
    return PhoneError.Refused(
      status: UInt16(status), code: detail?.error ?? "refused",
      message: detail?.message ?? HTTPURLResponse.localizedString(forStatusCode: status))
  }
}
