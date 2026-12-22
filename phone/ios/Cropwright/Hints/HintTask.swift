import Foundation
@preconcurrency import OPPhoneCore
import UIKit

/// The processing task of the on-device readings: it runs while the iPhone is on power. It reads the photos
/// already backed up that no reading has covered (when the server's configuration says it keeps readings), and
/// drafts titles for the memories the server asks about (when the server takes drafts and the person turned
/// drafting on). The server's own words for a refusal are a finished run, not a failed one.
@MainActor
enum ReadingTask {
  static func run(core: Core, defaults: UserDefaults, cancel: CancelToken) async -> Bool {
    guard let config = try? await core.serverConfig(cancel: cancel) else { return false }
    var finished = true
    if config.hints,
      !(await readPhotos(core: core, defaults: defaults, kinds: Set(config.hintKinds), cancel: cancel))
    {
      finished = false
    }
    if !(await draftTitles(core: core, defaults: defaults, serverTakes: config.titleDrafts, cancel: cancel)) {
      finished = false
    }
    return finished
  }

  private static func readPhotos(
    core: Core, defaults: UserDefaults, kinds: Set<HintKind>, cancel: CancelToken
  ) async -> Bool {
    let references = ReferenceIndex(scanner: LibraryScanner(reader: PhotoKitLibrary()))
    let run = HintRun(
      assets: core.backup(), queue: core.hints(), pictures: PhotoKitPictures(references: references),
      reader: HintReader(osVersion: UIDevice.current.systemVersion, kinds: kinds),
      cursor: HintCursor(defaults: defaults))
    do {
      _ = try await run.run(cancel: cancel)
      return true
    } catch {
      return false
    }
  }

  private static func draftTitles(
    core: Core, defaults: UserDefaults, serverTakes: Bool, cancel: CancelToken
  ) async -> Bool {
    let on = TitleSettings.isOn(defaults)
    let drafter = TitleDrafter(
      calls: core.titles(), writer: TitleModel.current(), isOn: { on }, serverTakes: serverTakes)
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
