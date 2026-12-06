import Foundation
import Testing

@testable import Cropwright

@Suite struct ConnectTests {
  @Test func addressWithoutASchemeIsHttps() {
    #expect(ServerAddress.normalise("photos.example.org")?.absoluteString == "https://photos.example.org")
    #expect(ServerAddress.normalise(" https://photos.example.org/ ")?.absoluteString == "https://photos.example.org")
    #expect(ServerAddress.normalise("http://192.168.1.20:4603")?.absoluteString == "http://192.168.1.20:4603")
  }

  @Test(arguments: ["", "   ", "not an address", "ftp://example.org", "https://", "nodot"])
  func nonsenseIsNotAnAddress(text: String) {
    #expect(ServerAddress.normalise(text) == nil)
  }

  @Test func qrCodeIsTheServedPhoneConnect() {
    let payload = ConnectPayload.parse(#"{"server_url": "https://photos.example.org", "library": "family"}"#)
    #expect(payload?.server.absoluteString == "https://photos.example.org")
    #expect(payload?.library == "family")
  }

  @Test func qrCodeMayCarryTheKeyOfTheServersCertificate() {
    let pin = Data(repeating: 7, count: 32).base64EncodedString()
    let payload = ConnectPayload.parse(
      #"{"server_url": "https://10.0.0.5:5185", "library": "family", "pin": "\#(pin)"}"#)
    #expect(payload?.pin?.base64 == pin)
    #expect(ConnectPayload.parse(#"{"server_url": "https://10.0.0.5:5185"}"#)?.pin == nil)
  }

  @Test func aKeyThatIsNotASha256OrBesideAPlainAddressIsNotACodeOfOurs() {
    #expect(ConnectPayload.parse(#"{"server_url": "https://10.0.0.5:5185", "pin": "AAAA"}"#) == nil)
    let pin = Data(repeating: 7, count: 32).base64EncodedString()
    #expect(ConnectPayload.parse(#"{"server_url": "http://10.0.0.5:4603", "pin": "\#(pin)"}"#) == nil)
  }

  @Test func qrCodeThatIsNotAPhoneConnectIsRefused() {
    #expect(ConnectPayload.parse("hello") == nil)
    #expect(ConnectPayload.parse(#"{"server_url": "nonsense"}"#) == nil)
  }

  /// RFC 7636 appendix B: the verifier and challenge the RFC itself gives.
  @Test func challengeMatchesTheRFC7636Example() {
    #expect(
      PKCE.challenge(for: "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk")
        == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM")
  }

  @Test func everyVerifierIsNewAndLongEnough() {
    let first = PKCE.make()
    #expect(first != PKCE.make())
    #expect(first.verifier.count >= 43)
    #expect(!first.verifier.contains("="))
  }

  @Test func connectURLCarriesTheChallengeAndNoSecret() throws {
    let request = ConnectRequest(
      server: try #require(URL(string: "https://photos.example.org")), deviceName: "Ana's iPhone",
      challenge: "abc", state: "xyz", library: "family")
    let url = try #require(request.url)
    let items = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems
    #expect(url.path == "/connect/phone")
    #expect(items?.first { $0.name == "challenge" }?.value == "abc")
    #expect(items?.first { $0.name == "platform" }?.value == "ios")
    #expect(items?.first { $0.name == "device_name" }?.value == "Ana's iPhone")
    #expect(items?.first { $0.name == "code_verifier" } == nil)
  }

  @Test func redirectIsReadAndAWrongSchemeIsNot() throws {
    let good = try #require(URL(string: "io.github.davidamacey.cropwright://connect?code=c1&state=s1"))
    #expect(ConnectResult.parse(good) == ConnectResult(code: "c1", state: "s1"))
    let other = try #require(URL(string: "https://evil.example/connect?code=c1&state=s1"))
    #expect(ConnectResult.parse(other) == nil)
  }
}
