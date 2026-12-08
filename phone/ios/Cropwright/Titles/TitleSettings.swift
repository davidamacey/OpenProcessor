import SwiftUI

/// The person's switch for title drafts. It is off until the person turns it on.
enum TitleSettings {
  static let key = "title_drafts"

  static func isOn(_ defaults: UserDefaults) -> Bool { defaults.bool(forKey: key) }
}

/// The Titles section of Settings: the switch, and when this iPhone cannot write titles, the reason.
struct TitleDraftSection: View {
  @AppStorage private var isOn: Bool
  private let ability: TitleAbility

  init(defaults: UserDefaults, writer: any TitleWriting = TitleModel.current()) {
    _isOn = AppStorage(wrappedValue: false, TitleSettings.key, store: defaults)
    ability = writer.ability
  }

  var body: some View {
    Section {
      Toggle("Suggest memory titles on this iPhone", isOn: $isOn)
        .disabled(ability != .ready)
        .accessibilityIdentifier("settings.titles")
    } header: {
      Text("Titles")
    } footer: {
      if case .unavailable(let why) = ability {
        Text(verbatim: why).accessibilityIdentifier("settings.titles.reason")
      } else {
        Text("Apple's on-device model suggests memory titles. Your library uses one only when you choose it.")
      }
    }
  }
}
