import Testing

@testable import Cropwright

@Suite struct SettingsTests {
  @Test func defaultsAreTheCarefulOnes() {
    let (defaults, suite) = makeDefaults()
    defer { defaults.removePersistentDomain(forName: suite) }
    let settings = DeviceSettings(defaults: defaults)
    #expect(settings.wifiOnly)
    #expect(!settings.cellular)
    #expect(settings.icloudOriginals)
    #expect(!settings.deleteSyncUp)
    #expect(!settings.deleteSyncDown)
    #expect(settings.cacheGB == 2)
    #expect(settings.freeUpDays == 30)
    #expect(DeviceSettings.freeUpChoices.first == DeviceSettings.freeUpNever, "Never is the first choice")
  }

  @Test func storedValuesAreReadUnderTheirStableNames() {
    let (defaults, suite) = makeDefaults()
    defer { defaults.removePersistentDomain(forName: suite) }
    defaults.set(false, forKey: "wifi_only")
    defaults.set(10, forKey: "cache_gb")
    defaults.set(true, forKey: "delete_sync_up")
    let settings = DeviceSettings(defaults: defaults)
    #expect(!settings.wifiOnly)
    #expect(settings.cacheGB == 10)
    #expect(settings.capBytes == 10_000_000_000)
    #expect(settings.deleteSyncUp)
  }

  @Test func reportCarriesEverySwitchByItsStableName() {
    let (defaults, suite) = makeDefaults()
    defer { defaults.removePersistentDomain(forName: suite) }
    #expect(
      Set(DeviceSettings(defaults: defaults).reported().keys) == [
        "wifi_only", "cellular", "icloud_originals", "cache_gb", "free_up_days", "delete_sync_up",
        "delete_sync_down",
      ])
  }

  @Test func forgetReturnsEverySwitchToItsDefault() {
    let (defaults, suite) = makeDefaults()
    defer { defaults.removePersistentDomain(forName: suite) }
    defaults.set(false, forKey: "wifi_only")
    defaults.set(5, forKey: "cache_gb")
    HintCursor(defaults: defaults).save("a cursor of the old library")
    let settings = DeviceSettings(defaults: defaults)
    settings.forget()
    #expect(HintCursor(defaults: defaults).after == nil)
    #expect(settings.wifiOnly)
    #expect(settings.cacheGB == 2)
  }

  @Test func forgetPutsTheTitlesSwitchBackToItsDefault() {
    let (defaults, suite) = makeDefaults()
    defer { defaults.removePersistentDomain(forName: suite) }
    defaults.set(!TitleSettings.defaultOn, forKey: TitleSettings.key)
    DeviceSettings(defaults: defaults).forget()
    #expect(TitleSettings.isOn(defaults) == TitleSettings.defaultOn, "the Titles switch is back to its default")
  }
}
