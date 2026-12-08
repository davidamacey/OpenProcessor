import AuthenticationServices
import Foundation
import UIKit

/// What the connect page needs to know and what the app needs back (INTERFACE section 9a).
struct ConnectRequest {
  let server: URL
  let deviceName: String
  let challenge: String
  let state: String
  let library: String?

  static let callbackScheme = "io.github.davidamacey.cropwright"

  /// `<server>/connect/phone?device_name=&platform=&challenge=&state=&library=`
  var url: URL? {
    guard var components = URLComponents(url: server, resolvingAgainstBaseURL: false) else { return nil }
    let base = components.path.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
    components.path = (base.isEmpty ? "" : "/" + base) + "/connect/phone"
    var items = [
      URLQueryItem(name: "device_name", value: deviceName),
      URLQueryItem(name: "platform", value: "ios"),
      URLQueryItem(name: "challenge", value: challenge),
      URLQueryItem(name: "state", value: state),
    ]
    if let library { items.append(URLQueryItem(name: "library", value: library)) }
    components.queryItems = items
    return components.url
  }
}

/// The one-time code the connect page handed back.
struct ConnectResult: Equatable {
  let code: String
  let state: String

  /// `io.github.davidamacey.cropwright://connect?code=<code>&state=<state>`
  static func parse(_ callback: URL) -> ConnectResult? {
    guard callback.scheme == ConnectRequest.callbackScheme,
      let items = URLComponents(url: callback, resolvingAgainstBaseURL: false)?.queryItems,
      let code = items.first(where: { $0.name == "code" })?.value, !code.isEmpty,
      let state = items.first(where: { $0.name == "state" })?.value
    else { return nil }
    return ConnectResult(code: code, state: state)
  }
}

enum SignInFailure: Error, Equatable {
  /// The person closed the browser sheet.
  case cancelled
  /// The answer was not the one asked for (no code, or another `state`).
  case mismatch
  case couldNotStart
}

/// Signs the person in at the server's own page, in the system browser.
@MainActor
protocol WebSignIn {
  func signIn(_ request: ConnectRequest) async throws -> ConnectResult
}

/// `ASWebAuthenticationSession` (RFC 8252: the system browser, not an embedded view), not ephemeral, so
/// the person's passkeys and password manager work.
/// https://developer.apple.com/documentation/authenticationservices/aswebauthenticationsession
@MainActor
final class SystemBrowserSignIn: NSObject, WebSignIn, ASWebAuthenticationPresentationContextProviding {
  // periphery:ignore - holds the session alive until its callback; nothing reads it
  private var session: ASWebAuthenticationSession?

  func signIn(_ request: ConnectRequest) async throws -> ConnectResult {
    guard let url = request.url else { throw SignInFailure.couldNotStart }
    let callback: URL = try await withCheckedThrowingContinuation { continuation in
      let session = ASWebAuthenticationSession(
        url: url, callbackURLScheme: ConnectRequest.callbackScheme
      ) { callback, error in
        if let callback {
          continuation.resume(returning: callback)
        } else if let error = error as? ASWebAuthenticationSessionError, error.code == .canceledLogin {
          continuation.resume(throwing: SignInFailure.cancelled)
        } else {
          continuation.resume(throwing: error ?? SignInFailure.couldNotStart)
        }
      }
      session.presentationContextProvider = self
      session.prefersEphemeralWebBrowserSession = false
      self.session = session
      if !session.start() { continuation.resume(throwing: SignInFailure.couldNotStart) }
    }
    session = nil
    guard let result = ConnectResult.parse(callback), result.state == request.state else {
      throw SignInFailure.mismatch
    }
    return result
  }

  /// The system calls this on the main thread.
  nonisolated func presentationAnchor(for session: ASWebAuthenticationSession) -> ASPresentationAnchor {
    MainActor.assumeIsolated {
      let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
      return scenes.flatMap(\.windows).first { $0.isKeyWindow } ?? ASPresentationAnchor()
    }
  }
}
