import SwiftUI

/// The person's switch for title drafts. It is on until the person turns it off: a draft is only a suggestion the
/// person uses or dismisses.
enum TitleSettings {
  static let key = "title_drafts"
  static let defaultOn = true

  /// A key never written is the default, not `false` (`UserDefaults.bool` answers `false` for a missing key).
  static func isOn(_ defaults: UserDefaults) -> Bool { defaults.object(forKey: key) as? Bool ?? defaultOn }
}

/// The Titles section of Settings: the switch, and when this iPhone cannot write titles, the reason.
struct TitleDraftSection: View {
  @AppStorage private var isOn: Bool
  private let ability: TitleAbility

  init(defaults: UserDefaults, writer: any TitleWriting = TitleModel.current()) {
    _isOn = AppStorage(wrappedValue: TitleSettings.defaultOn, TitleSettings.key, store: defaults)
    ability = writer.ability
  }

  /// The switch reads off while this iPhone cannot write titles, so a disabled switch never claims drafting runs.
  private var shown: Binding<Bool> {
    Binding(get: { isOn && ability == .ready }, set: { isOn = $0 })
  }

  var body: some View {
    Section {
      Toggle("Suggest memory titles on this iPhone", isOn: shown)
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
