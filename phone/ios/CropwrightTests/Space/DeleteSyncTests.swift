import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// Delete sync both ways: off by default (nothing offered), a list only while its switch is on, an act only
/// on the person's say, the trash with its undo, and the system call for what the library deleted.
@MainActor
@Suite struct DeleteSyncTests {
  private func rigWithDeletionOnThePhone() async throws -> SpaceRig {
    let rig = try await SpaceRig([.still("a", daysAgo: 35), .still("b", daysAgo: 36), .still("c", daysAgo: 37)])
    rig.rig.library.remove("a")
    rig.rig.library.remove("b")
    await rig.pass()
    return rig
  }

  @Test func bothSwitchesOffOffersNothingEvenWithDeletionsRecorded() async throws {
    let rig = try await rigWithDeletionOnThePhone()
    #expect(try rig.rig.backup.deletedOnPhone(after: nil, limit: 10).items.count == 2, "the core knows")
    try rig.markServerDeleted(["c"])
    await rig.sync.refresh()
    #expect(rig.sync.load == .loaded)
    #expect(rig.sync.deletedHere.isEmpty && rig.sync.deletedThere.isEmpty)
  }

  @Test func theSwitchesAreOffUntilThePersonTurnsThemOn() throws {
    let (defaults, suite) = makeDefaults()
    defer { defaults.removePersistentDomain(forName: suite) }
    let settings = DeviceSettings(defaults: defaults)
    #expect(!settings.deleteSyncUp && !settings.deleteSyncDown)
  }

  @Test func withTheSwitchOnWhatThePersonDeletedHereIsListed() async throws {
    let rig = try await rigWithDeletionOnThePhone()
    rig.settings.defaults.set(true, forKey: DeviceSettings.Key.deleteSyncUp)
    await rig.sync.refresh()
    #expect(Set(rig.sync.deletedHere.map(\.localRef)) == Set(["a", "b"].map(LibraryScanner.localRef(of:))))
    #expect(rig.sync.deletedThere.isEmpty, "the other switch is off")
  }

  @Test func confirmingTrashesOnTheServerAndTheUndoRestores() async throws {
    let rig = try await rigWithDeletionOnThePhone()
    rig.settings.defaults.set(true, forKey: DeviceSettings.Key.deleteSyncUp)
    await rig.sync.refresh()

    await rig.sync.trashOnServer()

    #expect(rig.sync.deletedHere.isEmpty)
    let done = try #require(rig.sync.done)
    #expect(done.undoIds.count == 2, "the server's trash holds both, named for the undo")
    #expect(try rig.rig.backup.deletedOnPhone(after: nil, limit: 10).items.isEmpty)

    await rig.sync.undoTrash()
    #expect(rig.sync.done?.undoIds.isEmpty == true)
    #expect(rig.sync.done?.sentence.contains("2") == true)
  }

  @Test func keepingThemInTheLibraryStopsTheAsking() async throws {
    let rig = try await rigWithDeletionOnThePhone()
    rig.settings.defaults.set(true, forKey: DeviceSettings.Key.deleteSyncUp)
    await rig.sync.refresh()
    await rig.sync.keepInLibrary()
    await rig.sync.refresh()
    #expect(rig.sync.deletedHere.isEmpty)
  }

  @Test func whatTheLibraryDeletedIsListedWithItsSizeAndDeletedHereOnConfirm() async throws {
    let rig = try await SpaceRig([.still("a", daysAgo: 35), .still("b", daysAgo: 36)])
    try rig.markServerDeleted(["a", "b"])
    rig.settings.defaults.set(true, forKey: DeviceSettings.Key.deleteSyncDown)
    await rig.sync.refresh()
    #expect(rig.sync.deletedThere.count == 2)
    #expect(rig.sync.bytesThere > 0)
    #expect(rig.deleter.calls.isEmpty, "listing deletes nothing")

    await rig.sync.deleteHere()

    #expect(rig.deleter.calls.map(\.count) == [2], "one system call")
    #expect(rig.sync.deletedThere.isEmpty)
    #expect(try rig.rig.backup.deletedOnServer(after: nil, limit: 10).items.isEmpty)
  }

  @Test func sayingNoToTheSystemLeavesTheListInPlace() async throws {
    let rig = try await SpaceRig([.still("a", daysAgo: 35)])
    try rig.markServerDeleted(["a"])
    rig.settings.defaults.set(true, forKey: DeviceSettings.Key.deleteSyncDown)
    rig.deleter.decline(from: 0)
    await rig.sync.refresh()
    await rig.sync.deleteHere()
    #expect(rig.sync.deletedThere.count == 1)
  }

  @Test func keepingThemOnThePhoneBacksThemUpAgain() async throws {
    let rig = try await SpaceRig([.still("a", daysAgo: 35)])
    try rig.markServerDeleted(["a"])
    rig.settings.defaults.set(true, forKey: DeviceSettings.Key.deleteSyncDown)
    await rig.sync.refresh()
    await rig.sync.backUpAgain()
    #expect(rig.sync.deletedThere.isEmpty)
    #expect(try rig.rig.backup.deletedOnServer(after: nil, limit: 10).items.isEmpty)
    #expect(try rig.rig.queued().count == 1, "it is queued for upload again")
  }

  @Test func aBatchThatFailsLeavesTheEarlierOnesRecordedAndOffTheList() async throws {
    let names = (0..<501).map { "p\($0)" }
    let rig = try await SpaceRig(names.map { .still($0, daysAgo: 35) })
    try rig.markServerDeleted(names)
    rig.settings.defaults.set(true, forKey: DeviceSettings.Key.deleteSyncDown)
    await rig.sync.refresh()
    rig.deleter.fail(from: 1)

    await rig.sync.deleteHere()

    guard case .failed = rig.sync.load else {
      Issue.record("expected failed, got \(rig.sync.load)")
      return
    }
    #expect(rig.sync.deletedThere.count == 1)
    #expect(try rig.rig.backup.deletedOnServer(after: nil, limit: 500).items.count == 1)
  }
}
