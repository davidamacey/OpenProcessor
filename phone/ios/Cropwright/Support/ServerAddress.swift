import Foundation

/// What the person types or scans to name his server.
enum ServerAddress {
  /// `photos.example.org` becomes `https://photos.example.org`; anything that is not an http(s) address
  /// with a host is `nil`.
  static func normalise(_ text: String) -> URL? {
    var trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty, !trimmed.contains(" ") else { return nil }
    if !trimmed.contains("://") { trimmed = "https://" + trimmed }
    while trimmed.hasSuffix("/") { trimmed.removeLast() }
    guard let components = URLComponents(string: trimmed),
      let scheme = components.scheme?.lowercased(), scheme == "http" || scheme == "https",
      let host = components.host, host.contains(".") || host == "localhost",
      components.query == nil, components.fragment == nil
    else { return nil }
    return components.url
  }
}

/// What the Phones page's QR code carries: `{"server_url": ..., "library": ...}` and, while the install signs its
/// certificate with its own authority, `"pin"`: the base64 SHA-256 of the key of the certificate the server serves
/// (no credential in it). The app trusts exactly that key for this server (`ServerTrust`). A code made on a
/// signed-in computer also carries `"pairing"`, its one-time code: the person approves this iPhone on that computer
/// instead of signing in on the phone. It is worth nothing to the app that does not hold the PKCE verifier.
struct ConnectPayload: Equatable {
  let server: URL
  let library: String?
  let pin: ServerPin?
  let pairing: String?

  private struct Wire: Decodable {
    let serverUrl: String
    let library: String?
    let pin: String?
    let pairing: String?
  }

  /// The server's form of a pairing code (base64url, 16 to 128 characters); anything else is no pairing, and the
  /// app signs in at the server's page as it does for a code without one.
  private static func validPairing(_ code: String?) -> String? {
    guard let code, (16...128).contains(code.count),
      code.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") })
    else { return nil }
    return code
  }

  static func parse(_ text: String) -> ConnectPayload? {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    guard let wire = try? decoder.decode(Wire.self, from: Data(text.utf8)),
      let server = ServerAddress.normalise(wire.serverUrl)
    else { return nil }
    let pairing = validPairing(wire.pairing)
    guard let text = wire.pin else {
      return ConnectPayload(server: server, library: wire.library, pin: nil, pairing: pairing)
    }
    // A key is only a way to trust a server over https: anything else is not a code of ours.
    guard server.scheme == "https", let pin = ServerPin(base64: text) else { return nil }
    return ConnectPayload(server: server, library: wire.library, pin: pin, pairing: pairing)
  }
}
