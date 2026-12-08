import Foundation
import Security
import Testing

@testable import Cropwright

@Suite struct KeychainStoreTests {
  private let service = "cropwright.tests." + UUIDString.make()

  private func makeStore(service: String? = nil, accessGroup: String? = nil) -> KeychainStore {
    KeychainStore(service: service ?? self.service, accessGroup: accessGroup)
  }

  @Test func writtenSecretIsReadBack() throws {
    let store = makeStore()
    defer { store.remove("key") }
    try store.write("op_abc_secret", account: "key")
    #expect(store.read("key") == "op_abc_secret")
  }

  @Test func overwriteReplacesTheSecret() throws {
    let store = makeStore()
    defer { store.remove("key") }
    try store.write("first", account: "key")
    try store.write("second", account: "key")
    #expect(store.read("key") == "second")
  }

  @Test func anotherServiceNeverSeesTheSecret() throws {
    let store = makeStore()
    defer { store.remove("key") }
    try store.write("op_abc_secret", account: "key")
    #expect(makeStore(service: "cropwright.tests.other").read("key") == nil)
  }

  @Test func anotherAccessGroupNeverSeesTheSecret() throws {
    let store = makeStore()
    defer { store.remove("key") }
    try store.write("op_abc_secret", account: "key")
    #expect(makeStore(accessGroup: "ABCDE12345.not.ours").read("key") == nil)
  }

  @Test func secretStaysOnThisDevice() throws {
    let store = makeStore()
    defer { store.remove("key") }
    try store.write("op_abc_secret", account: "key")
    #expect(store.accessibility(of: "key") == kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly as String)
  }

  @Test func removeForgetsTheSecret() throws {
    let store = makeStore()
    try store.write("op_abc_secret", account: "key")
    store.remove("key")
    #expect(store.read("key") == nil)
  }
}

enum UUIDString {
  static func make() -> String { UUID().uuidString }
}
