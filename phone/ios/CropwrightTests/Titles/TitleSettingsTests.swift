import Foundation
import Testing

@testable import Cropwright

@Suite struct TitleSettingsTests {
  private func defaults() -> UserDefaults {
    let name = "TitleSettingsTests.\(UUID().uuidString)"
    let store = UserDefaults(suiteName: name)!
    store.removePersistentDomain(forName: name)
    return store
  }

  @Test func theSwitchIsOnUntilThePersonTurnsItOff() {
    #expect(TitleSettings.isOn(defaults()))
  }

  @Test func aSwitchTurnedOffStaysOffAndOnStaysOn() {
    let store = defaults()
    store.set(false, forKey: TitleSettings.key)
    #expect(!TitleSettings.isOn(store))
    store.set(true, forKey: TitleSettings.key)
    #expect(TitleSettings.isOn(store))
  }
}
