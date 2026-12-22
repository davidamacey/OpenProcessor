import Foundation
import OPPhoneCore

/// The switches the person sets on this iPhone: their keys and defaults, and a reading of what is stored.
/// The settings screen writes them through `@AppStorage` (SwiftUI's own persistence); the backup lanes and
/// the device report read them here. The server's Phones page shows what the report carries.
/// https://developer.apple.com/documentation/swiftui/appstorage
struct DeviceSettings {
  enum Key {
    static let wifiOnly = "wifi_only"
    static let cellular = "cellular"
    static let icloudOriginals = "icloud_originals"
    static let cacheGB = "cache_gb"
    static let freeUpDays = "free_up_days"
    static let deleteSyncUp = "delete_sync_up"
    static let deleteSyncDown = "delete_sync_down"
    /// Not a reported setting: pausing is the person's state of the backup, kept across launches.
    static let backupPaused = "backup_paused"
  }

  enum Default {
    static let wifiOnly = true
    static let cellular = false
    static let icloudOriginals = true
    static let cacheGB = 2
    static let freeUpDays = 30
    static let deleteSyncUp = false
    static let deleteSyncDown = false
    static let backupPaused = false
  }

  static let cacheChoices = [1, 2, 5, 10]
  /// The free-up setting that turns freeing up off; every other choice is an age in days.
  static let freeUpNever = 0
  static let freeUpChoices = [freeUpNever, 7, 30, 60, 90, 180]

  let defaults: UserDefaults

  var wifiOnly: Bool { flag(Key.wifiOnly, Default.wifiOnly) }
  var cellular: Bool { flag(Key.cellular, Default.cellular) }
  var icloudOriginals: Bool { flag(Key.icloudOriginals, Default.icloudOriginals) }
  var cacheGB: Int { number(Key.cacheGB, Default.cacheGB) }
  var freeUpDays: Int { number(Key.freeUpDays, Default.freeUpDays) }
  var deleteSyncUp: Bool { flag(Key.deleteSyncUp, Default.deleteSyncUp) }
  var deleteSyncDown: Bool { flag(Key.deleteSyncDown, Default.deleteSyncDown) }
  var backupPaused: Bool { flag(Key.backupPaused, Default.backupPaused) }

  var capBytes: UInt64 { UInt64(cacheGB) * 1_000_000_000 }

  /// What the device report carries.
  func reported() -> [String: SettingValue] {
    [
      Key.wifiOnly: .flag(value: wifiOnly),
      Key.cellular: .flag(value: cellular),
      Key.icloudOriginals: .flag(value: icloudOriginals),
      Key.cacheGB: .number(value: Int64(cacheGB)),
      Key.freeUpDays: .number(value: Int64(freeUpDays)),
      Key.deleteSyncUp: .flag(value: deleteSyncUp),
      Key.deleteSyncDown: .flag(value: deleteSyncDown),
    ]
  }

  func setBackupPaused(_ paused: Bool) {
    defaults.set(paused, forKey: Key.backupPaused)
  }

  func forget() {
    for key in [
      Key.wifiOnly, Key.cellular, Key.icloudOriginals, Key.cacheGB, Key.freeUpDays, Key.deleteSyncUp,
      Key.deleteSyncDown, Key.backupPaused, TitleSettings.key, HintCursor.key,
    ] {
      defaults.removeObject(forKey: key)
    }
  }

  private func flag(_ key: String, _ fallback: Bool) -> Bool {
    defaults.object(forKey: key) as? Bool ?? fallback
  }

  private func number(_ key: String, _ fallback: Int) -> Int {
    defaults.object(forKey: key) as? Int ?? fallback
  }
}
