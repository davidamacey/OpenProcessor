import Foundation
import Testing

/// The app's privacy manifest (https://developer.apple.com/documentation/bundleresources/privacy-manifest-files):
/// no tracking, and the required-reason APIs it uses. A change here is a review decision, so the list is exact.
@Suite struct PrivacyManifestTests {
  private func manifest() throws -> [String: Any] {
    let url = try #require(Bundle.main.url(forResource: "PrivacyInfo", withExtension: "xcprivacy"))
    let plist = try PropertyListSerialization.propertyList(from: Data(contentsOf: url), format: nil)
    return try #require(plist as? [String: Any])
  }

  @Test func appDoesNotTrack() throws {
    let manifest = try manifest()
    #expect(manifest["NSPrivacyTracking"] as? Bool == false)
    #expect((manifest["NSPrivacyTrackingDomains"] as? [String])?.isEmpty == true)
  }

  @Test func appDeclaresExactlyItsRequiredReasonAPIs() throws {
    let entries = try #require(try manifest()["NSPrivacyAccessedAPITypes"] as? [[String: Any]])
    var reasons: [String: Set<String>] = [:]
    for entry in entries {
      let category = try #require(entry["NSPrivacyAccessedAPIType"] as? String)
      reasons[category, default: []].formUnion(entry["NSPrivacyAccessedAPITypeReasons"] as? [String] ?? [])
    }
    #expect(
      reasons == [
        "NSPrivacyAccessedAPICategoryUserDefaults": ["CA92.1"],
        "NSPrivacyAccessedAPICategoryFileTimestamp": ["C617.1"],
      ])
  }

  @Test func onlyTheDeviceIdIsCollectedAndNeverForTracking() throws {
    let collected = try #require(try manifest()["NSPrivacyCollectedDataTypes"] as? [[String: Any]])
    #expect(collected.count == 1)
    #expect(collected.first?["NSPrivacyCollectedDataType"] as? String == "NSPrivacyCollectedDataTypeDeviceID")
    #expect(collected.first?["NSPrivacyCollectedDataTypeTracking"] as? Bool == false)
  }
}
