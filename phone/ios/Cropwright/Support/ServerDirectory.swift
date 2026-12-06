import Foundation
import OPPhoneCore

/// The three server calls that come before a library is chosen or after the device is forgotten, so the
/// core (which is bound to one library) does not make them: the sign-in methods, the person's
/// libraries, and the forgetting of this device.
protocol ServerDirectory {
  func authStatus(server: URL) async throws -> AuthStatus
  func libraries(server: URL, secret: String) async throws -> [Library]
  func forgetDevice(server: URL, secret: String, library: String, deviceID: String) async throws
}

/// The live implementation over `URLSession`. Failures become the core's `PhoneError`, so the screens
/// have one kind of failure to show.
struct HTTPServerDirectory: ServerDirectory {
  let session: URLSession

  /// A session whose server-trust challenges `trust` answers: by the pinned key when the connect code carried
  /// one, by the system otherwise.
  init(trust: ServerTrust) {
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

  func forgetDevice(server: URL, secret: String, library: String, deviceID: String) async throws {
    var forget = try request(
      server, path: "/curation/projects/\(library)/library/phone/devices/\(deviceID)", secret: secret)
    forget.httpMethod = "DELETE"
    _ = try await send(forget)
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
