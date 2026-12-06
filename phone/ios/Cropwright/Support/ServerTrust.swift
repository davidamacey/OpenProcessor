import CryptoKit
import Foundation
import Security
import Synchronization

/// Trusting one server by the key of its certificate, for an install that signs its certificate with its
/// own authority. The Phones page's connect code carries the base64 SHA-256 of the public key of the
/// certificate the web app serves (its SubjectPublicKeyInfo, the pin format of RFC 7469); the app that
/// scanned it trusts exactly that key for that server, so nothing is installed on the phone. The
/// certificate must also be inside its validity dates; the hostname and the chain are not checked, the
/// key is the whole trust.
/// https://developer.apple.com/documentation/foundation/performing-manual-server-trust-authentication
struct ServerPin: Equatable, Sendable {
  let digest: Data

  /// The base64 of a 32-byte SHA-256; anything else is not a pin.
  init?(base64: String) {
    guard let data = Data(base64Encoded: base64.trimmingCharacters(in: .whitespacesAndNewlines)), data.count == 32
    else { return nil }
    digest = data
  }

  var base64: String { digest.base64EncodedString() }

  /// Whether the DER certificate holds the pinned key and is valid at `date`.
  func accepts(certificate der: Data, at date: Date = Date()) -> Bool {
    guard let parts = CertificateParts(der: der), parts.notBefore <= date, date <= parts.notAfter else { return false }
    return Data(SHA256.hash(data: parts.subjectPublicKeyInfo)) == digest
  }
}

/// What the app reads of a certificate: its validity and the DER of its SubjectPublicKeyInfo. Apple has no
/// call for the second (a `SecKey` exports the bare key), so the fixed layout of RFC 5280 section 4.1 is
/// walked: Certificate, TBSCertificate, then the optional version, serial number, signature algorithm,
/// issuer, validity, subject and the key.
struct CertificateParts: Equatable {
  let notBefore: Date
  let notAfter: Date
  let subjectPublicKeyInfo: Data

  init?(der: Data) {
    var reader = DERReader(der)
    guard var certificate = reader.sequence(), var tbs = certificate.sequence() else { return nil }
    if tbs.peekTag == 0xA0 { _ = tbs.element() }  // [0] version
    guard tbs.element() != nil, tbs.element() != nil, tbs.element() != nil,  // serial, signature, issuer
      var validity = tbs.sequence(), let before = validity.time(), let after = validity.time(),
      tbs.element() != nil,  // subject
      let key = tbs.element()
    else { return nil }
    notBefore = before
    notAfter = after
    subjectPublicKeyInfo = key
  }
}

/// A minimal reader of DER (ITU-T X.690): one element at a time, definite lengths only.
struct DERReader {
  private let bytes: [UInt8]
  private var position = 0

  init(_ data: Data) { bytes = Array(data) }

  var peekTag: UInt8? { position < bytes.count ? bytes[position] : nil }

  private struct Element {
    let tag: UInt8
    let header: Range<Int>
    let body: Range<Int>
  }

  /// The next element's header and body, or nil at the end or on a length that does not fit.
  private mutating func next() -> Element? {
    guard position + 2 <= bytes.count else { return nil }
    let start = position
    let tag = bytes[position]
    var length = Int(bytes[position + 1])
    var cursor = position + 2
    if length & 0x80 != 0 {
      let count = length & 0x7F
      guard count >= 1, count <= 4, cursor + count <= bytes.count else { return nil }
      length = bytes[cursor..<cursor + count].reduce(0) { ($0 << 8) | Int($1) }
      cursor += count
    }
    guard cursor + length <= bytes.count else { return nil }
    position = cursor + length
    return Element(tag: tag, header: start..<cursor, body: cursor..<cursor + length)
  }

  /// The next element, skipped.
  mutating func element() -> Data? { next().map { Data(bytes[$0.header.lowerBound..<$0.body.upperBound]) } }

  /// The next element, when it is a SEQUENCE, as a reader over its body.
  mutating func sequence() -> DERReader? {
    guard let found = next(), found.tag == 0x30 else { return nil }
    return DERReader(Data(bytes[found.body]))
  }

  /// The next element read as a UTCTime or GeneralizedTime (always UTC, `Z`).
  mutating func time() -> Date? {
    guard let found = next(), found.tag == 0x17 || found.tag == 0x18,
      let text = String(bytes: bytes[found.body], encoding: .ascii)
    else { return nil }
    var digits = text
    guard digits.hasSuffix("Z") else { return nil }
    digits.removeLast()
    if found.tag == 0x17 {
      // UTCTime YYMMDDHHMMSS: years 50-99 are 19xx, 00-49 are 20xx (RFC 5280 section 4.1.2.5.1)
      guard digits.count == 12, let year = Int(digits.prefix(2)) else { return nil }
      digits = (year >= 50 ? "19" : "20") + digits
    }
    guard digits.count == 14 else { return nil }
    let parts = [4, 2, 2, 2, 2, 2].reduce(into: (numbers: [Int](), rest: Substring(digits))) { state, size in
      state.numbers.append(Int(state.rest.prefix(size)) ?? -1)
      state.rest = state.rest.dropFirst(size)
    }.numbers
    guard !parts.contains(-1) else { return nil }
    var components = DateComponents()
    components.timeZone = TimeZone(identifier: "UTC")
    (components.year, components.month, components.day) = (parts[0], parts[1], parts[2])
    (components.hour, components.minute, components.second) = (parts[3], parts[4], parts[5])
    return Calendar(identifier: .gregorian).date(from: components)
  }
}

/// The pin in force, shared by every session that talks to the server: the directory calls and the
/// background uploads. The scanned pin is held in memory while the person signs in, kept when the sign-in
/// succeeds, and forgotten at sign-out.
/// (Sharing it is safe: `UserDefaults` is thread-safe and the held pin is behind a `Mutex`.)
final class ServerTrust: @unchecked Sendable {
  private static let key = "server_pin"
  private let defaults: UserDefaults
  private let held: Mutex<ServerPin?>

  init(defaults: UserDefaults = .standard) {
    self.defaults = defaults
    held = Mutex(defaults.string(forKey: Self.key).flatMap(ServerPin.init(base64:)))
  }

  var pin: ServerPin? { held.withLock { $0 } }

  /// The pin of a scanned code, or nil for a typed address (the system's trust).
  func use(_ pin: ServerPin?) { held.withLock { $0 = pin } }

  /// The sign-in succeeded: the pin in force is the one every later run reads.
  func keep() {
    if let pin { defaults.set(pin.base64, forKey: Self.key) } else { defaults.removeObject(forKey: Self.key) }
  }

  func forget() {
    held.withLock { $0 = nil }
    defaults.removeObject(forKey: Self.key)
  }

  /// The answer to a server-trust challenge: with a pin, the key decides (the system is not asked); without
  /// one the system's own evaluation runs. Other kinds of challenge are left to the system.
  func answer(
    _ challenge: URLAuthenticationChallenge
  ) -> (disposition: URLSession.AuthChallengeDisposition, credential: URLCredential?) {
    guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
      let pin, let trust = challenge.protectionSpace.serverTrust
    else { return (.performDefaultHandling, nil) }
    guard let chain = SecTrustCopyCertificateChain(trust) as? [SecCertificate], let leaf = chain.first,
      pin.accepts(certificate: SecCertificateCopyData(leaf) as Data)
    else { return (.cancelAuthenticationChallenge, nil) }
    return (.useCredential, URLCredential(trust: trust))
  }
}

/// The session delegate of the directory calls: it hands every server-trust challenge to [ServerTrust].
final class PinnedSessionDelegate: NSObject, URLSessionDelegate, @unchecked Sendable {
  private let trust: ServerTrust

  init(trust: ServerTrust) { self.trust = trust }

  func urlSession(
    _ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
    completionHandler: @escaping @Sendable (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
  ) {
    let answer = trust.answer(challenge)
    completionHandler(answer.disposition, answer.credential)
  }
}
