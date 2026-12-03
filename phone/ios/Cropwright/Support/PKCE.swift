import CryptoKit
import Foundation
import Security

/// The proof key of RFC 7636 (method S256): the verifier stays in memory, the challenge goes to the
/// server, and the one-time code is only worth something to the app that holds the verifier.
/// https://datatracker.ietf.org/doc/html/rfc7636#section-4
struct PKCE: Equatable {
  let verifier: String

  var challenge: String { Self.challenge(for: verifier) }

  static func make() -> PKCE {
    PKCE(verifier: randomToken(bytes: 32))
  }

  static func challenge(for verifier: String) -> String {
    base64URL(Data(SHA256.hash(data: Data(verifier.utf8))))
  }

  /// A random URL-safe token (also the `state` of the connect call).
  static func randomToken(bytes count: Int) -> String {
    var bytes = [UInt8](repeating: 0, count: count)
    let status = SecRandomCopyBytes(kSecRandomDefault, count, &bytes)
    if status != errSecSuccess {
      return UUID().uuidString.replacingOccurrences(of: "-", with: "")
        + UUID().uuidString.replacingOccurrences(of: "-", with: "")
    }
    return base64URL(Data(bytes))
  }

  static func base64URL(_ data: Data) -> String {
    data.base64EncodedString()
      .replacingOccurrences(of: "+", with: "-")
      .replacingOccurrences(of: "/", with: "_")
      .replacingOccurrences(of: "=", with: "")
  }
}
