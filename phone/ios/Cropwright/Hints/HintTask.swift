import Foundation
@preconcurrency import OPPhoneCore

/// The processing task of the on-device readings: it runs while the iPhone is on power, and drafts titles for the
/// memories the server asks about when the person turned drafting on. A server that takes no drafts refuses with
/// its own words, which is a finished run, not a failed one.
@MainActor
enum ReadingTask {
  static func run(core: Core, defaults: UserDefaults, cancel: CancelToken) async -> Bool {
    let on = TitleSettings.isOn(defaults)
    let drafter = TitleDrafter(calls: core.titles(), writer: TitleModel.current(), isOn: { on })
    do {
      _ = try await drafter.run(cancel: cancel)
      return true
    } catch PhoneError.Refused {
      return true
    } catch {
      return false
    }
  }
}
