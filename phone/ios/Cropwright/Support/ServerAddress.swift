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

/// What the Phones page's QR code carries: `JSON.stringify` of the served `PhoneConnect`,
/// `{"server_url": ..., "library": ...}` (no credential in it).
struct ConnectPayload: Equatable {
  let server: URL
  let library: String?

  private struct Wire: Decodable {
    let serverURL: String
    let library: String?

    enum CodingKeys: String, CodingKey {
      case serverURL = "server_url"
      case library
    }
  }

  static func parse(_ text: String) -> ConnectPayload? {
    guard let wire = try? JSONDecoder().decode(Wire.self, from: Data(text.utf8)),
      let server = ServerAddress.normalise(wire.serverURL)
    else { return nil }
    return ConnectPayload(server: server, library: wire.library)
  }
}
