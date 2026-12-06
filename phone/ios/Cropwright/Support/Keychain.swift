import Foundation
import Security

/// Where the app keeps its secrets: the device key's secret and the device id.
protocol SecretStore {
  func read(_ account: String) -> String?
  func write(_ value: String, account: String) throws
  func remove(_ account: String)
}

struct KeychainError: Error, Equatable {
  // periphery:ignore - the OSStatus is what a debugger or a crash report shows of the error
  let status: OSStatus
}

/// Keychain Services (`kSecClassGenericPassword`). Every query names the service and, when one is
/// given, the access group, so an item of another service or group is never returned. Items are
/// `kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`: a background task can read the credential after
/// the first unlock, and it never leaves this device (no backup, no sync).
/// https://developer.apple.com/documentation/security/keychain-services
struct KeychainStore: SecretStore {
  let service: String
  let accessGroup: String?

  init(service: String, accessGroup: String? = nil) {
    self.service = service
    self.accessGroup = accessGroup
  }

  private func query(_ account: String) -> [String: Any] {
    var query: [String: Any] = [
      kSecClass as String: kSecClassGenericPassword,
      kSecAttrService as String: service,
      kSecAttrAccount as String: account,
    ]
    if let accessGroup {
      query[kSecAttrAccessGroup as String] = accessGroup
    }
    return query
  }

  func read(_ account: String) -> String? {
    var query = query(account)
    query[kSecReturnData as String] = true
    query[kSecMatchLimit as String] = kSecMatchLimitOne
    var item: CFTypeRef?
    guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess,
      let data = item as? Data
    else { return nil }
    return String(data: data, encoding: .utf8)
  }

  func write(_ value: String, account: String) throws {
    remove(account)
    var attributes = query(account)
    attributes[kSecValueData as String] = Data(value.utf8)
    attributes[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
    let status = SecItemAdd(attributes as CFDictionary, nil)
    guard status == errSecSuccess else { throw KeychainError(status: status) }
  }

  func remove(_ account: String) {
    SecItemDelete(query(account) as CFDictionary)
  }

  // periphery:ignore - called by KeychainStoreTests only, which scans without the test targets
  /// The accessibility class stored with an item (for the test that proves the class).
  func accessibility(of account: String) -> String? {
    var query = query(account)
    query[kSecReturnAttributes as String] = true
    query[kSecMatchLimit as String] = kSecMatchLimitOne
    var item: CFTypeRef?
    guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess,
      let attributes = item as? [String: Any]
    else { return nil }
    return attributes[kSecAttrAccessible as String] as? String
  }
}

/// The names the app stores its secrets under.
enum SecretAccount {
  static let deviceKey = "device-key"
  static let deviceID = "device-id"
}
