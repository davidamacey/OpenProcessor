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
/// (no credential in it). The app trusts exactly that key for this server (`ServerTrust`).
struct ConnectPayload: Equatable {
  let server: URL
  let library: String?
  let pin: ServerPin?

  private struct Wire: Decodable {
    let serverUrl: String
    let library: String?
    let pin: String?
  }

  static func parse(_ text: String) -> ConnectPayload? {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    guard let wire = try? decoder.decode(Wire.self, from: Data(text.utf8)),
      let server = ServerAddress.normalise(wire.serverUrl)
    else { return nil }
    guard let text = wire.pin else { return ConnectPayload(server: server, library: wire.library, pin: nil) }
    // A key is only a way to trust a server over https: anything else is not a code of ours.
    guard server.scheme == "https", let pin = ServerPin(base64: text) else { return nil }
    return ConnectPayload(server: server, library: wire.library, pin: pin)
  }
}
