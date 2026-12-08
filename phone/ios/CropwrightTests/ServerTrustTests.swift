import Foundation
import Testing

@testable import Cropwright

/// A certificate made with `openssl req -x509` (a P-256 key, valid from 2026-12-06 for a hundred years), and the
/// pin `openssl x509 -pubkey | openssl pkey -pubin -outform DER | openssl dgst -sha256 -binary | openssl base64`
/// gives for it: the two sides of the comparison come from a tool that is not this code.
private let certificateBase64 = """
  MIIBmzCCAUKgAwIBAgIUe9ttNjc9P9dqL9y/utc0if7h7FQwCgYIKoZIzj0EAwIwGjEYMBYGA1UE
  AwwPY3JvcHdyaWdodC10ZXN0MCAXDTI2MTIwNjA1NDMwOFoYDzIxMjYxMTEyMDU0MzA4WjAaMRgw
  FgYDVQQDDA9jcm9wd3JpZ2h0LXRlc3QwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAARt3pUXubNp
  w8IVDbaANR/eZek8/QyBLoeqS+4dWheFJBE2iIjYxs1se98FngNwRBn4Vz1GPJZaamGAJf2Vhcir
  o2QwYjAdBgNVHQ4EFgQUpScYHs3+IEl8ij5JnVlnbV1RtPkwHwYDVR0jBBgwFoAUpScYHs3+IEl8
  ij5JnVlnbV1RtPkwDwYDVR0TAQH/BAUwAwEB/zAPBgNVHREECDAGhwTAAAIUMAoGCCqGSM49BAMC
  A0cAMEQCIHKyFjoCf8Lu4yU/JzDIL1A4GFqD7Zsw2AxzzzuV4UQlAiA4Vtcg7uis8HXrdsExmM4c
  La6teRjpoa4Pk8ndZRg/zQ==
  """
// A decode failure leaves empty data, which every test below then fails on (no pin matches, no parts parse).
private let certificate = Data(base64Encoded: certificateBase64, options: .ignoreUnknownCharacters) ?? Data()
private let pinText = "Yk3gRpATpQ6QPx64atGNHk+XBMQe1Wt4iagbQK62ZkE="
private let inside = Date(timeIntervalSince1970: 1_900_000_000)  // 2030

@Suite struct ServerTrustTests {
  @Test func aPinIsTheBase64OfASha256AndNothingElse() {
    #expect(ServerPin(base64: pinText)?.base64 == pinText)
    for bad in ["", "not base64!", "AAAA", Data(repeating: 1, count: 31).base64EncodedString()] {
      #expect(ServerPin(base64: bad) == nil, "\(bad)")
    }
  }

  @Test func theKeyOfTheCertificateIsTheKeyToolsHash() throws {
    let pin = try #require(ServerPin(base64: pinText))
    #expect(pin.accepts(certificate: certificate, at: inside))
  }

  @Test func anotherKeyIsRefused() throws {
    let other = try #require(ServerPin(base64: Data(repeating: 7, count: 32).base64EncodedString()))
    #expect(!other.accepts(certificate: certificate, at: inside))
  }

  @Test func theCertificateMustBeInsideItsDates() throws {
    let pin = try #require(ServerPin(base64: pinText))
    let parts = try #require(CertificateParts(der: certificate))
    #expect(!pin.accepts(certificate: certificate, at: parts.notBefore.addingTimeInterval(-60)))
    #expect(!pin.accepts(certificate: certificate, at: parts.notAfter.addingTimeInterval(60)))
    #expect(pin.accepts(certificate: certificate, at: parts.notBefore.addingTimeInterval(60)))
  }

  @Test func theDatesAreReadAsUTC() throws {
    let parts = try #require(CertificateParts(der: certificate))
    #expect(parts.notBefore == Date(timeIntervalSince1970: 1_796_535_788))  // 2026-12-06T05:43:08Z
    #expect(parts.notAfter.timeIntervalSince1970 > 4_900_000_000)  // 2126
  }

  @Test func bytesThatAreNotACertificateAreRefused() throws {
    let pin = try #require(ServerPin(base64: pinText))
    #expect(!pin.accepts(certificate: Data(), at: inside))
    #expect(!pin.accepts(certificate: Data("hello".utf8), at: inside))
    #expect(!pin.accepts(certificate: certificate.prefix(100), at: inside))
  }

  @Test func theScannedPinIsHeldForTheSignInAndKeptOnlyWhenItSucceeds() throws {
    let (defaults, suite) = makeDefaults()
    defer { defaults.removePersistentDomain(forName: suite) }
    let trust = ServerTrust(defaults: defaults)
    let pin = try #require(ServerPin(base64: pinText))
    trust.use(pin)
    #expect(ServerTrust(defaults: defaults).pin == nil)  // a later run does not have it yet
    trust.keep()
    #expect(ServerTrust(defaults: defaults).pin == pin)
    trust.use(nil)  // a typed address
    trust.keep()
    #expect(ServerTrust(defaults: defaults).pin == nil)
  }

  @Test func signingOutForgetsThePin() throws {
    let (defaults, suite) = makeDefaults()
    defer { defaults.removePersistentDomain(forName: suite) }
    let trust = ServerTrust(defaults: defaults)
    trust.use(ServerPin(base64: pinText))
    trust.keep()
    trust.forget()
    #expect(trust.pin == nil)
    #expect(ServerTrust(defaults: defaults).pin == nil)
  }
}
