import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// Free up space: what is offered, what is never offered, one system call per batch of 500, the person's
/// no, and what the core and the log record afterwards.
@MainActor
@Suite struct SpaceControllerTests {
  private func ready(_ space: SpaceController) -> SpaceOffer? {
    if case .ready(let offer) = space.state { return offer }
    return nil
  }

  private func refs(_ identifiers: [String]) -> [String] { identifiers.map(LibraryScanner.localRef(of:)) }

  @Test func onlyProvedPhotosOlderThanTheSettingAreOffered() async throws {
    let rig = try await SpaceRig([.still("old", daysAgo: 35), .still("recent", daysAgo: 5)])
    await rig.space.check()
    #expect(ready(rig.space)?.refs == refs(["old"]))
    #expect(rig.deleter.calls.isEmpty, "checking deletes nothing")
  }

  @Test func withTheSettingOnNeverNothingIsOfferedAndTheServerIsNotAsked() async throws {
    let rig = try await SpaceRig([.still("old", daysAgo: 35), .still("recent", daysAgo: 5)])
    rig.settings.defaults.set(0, forKey: DeviceSettings.Key.freeUpDays)
    await rig.space.check()
    #expect(ready(rig.space) == nil, "0 is Never: nothing is offered")

    // A server that refuses everything would fail the check if it were asked.
    let space = SpaceController(
      parts: SpaceParts(
        backup: try rig.refusingBackup(), scanner: rig.rig.controller.parts.scanner, deleter: rig.deleter,
        settings: rig.settings, clock: { SpaceRig.now }))
    await space.check()
    #expect(space.state == .off)
    #expect(rig.space.state == .off)
    #expect(rig.deleter.calls.isEmpty)
  }

  @Test func aPhotoNotYetUploadedIsNeverOffered() async throws {
    let rig = try await SpaceRig([.still("backed", daysAgo: 35)])
    rig.rig.library.add(.still("waiting", daysAgo: 36))
    await rig.rig.runWithoutUploading()
    await rig.space.check()
    #expect(ready(rig.space)?.refs == refs(["backed"]))
  }

  @Test func photosOfAKeepAlbumStayEvenWhenOldAndBackedUp() async throws {
    let rig = try await SpaceRig([.still("keep", daysAgo: 35), .still("free", daysAgo: 36)])
    rig.rig.library.putInAlbum("Family", ["keep"])
    rig.space.chooseKept(["Family"])
    await rig.space.check()
    let offer = try #require(ready(rig.space))
    #expect(offer.refs == refs(["free"]))
    #expect(offer.keptByAlbum == 1)
  }

  @Test func nothingToFreeSaysSoWithoutDeleting() async throws {
    let rig = try await SpaceRig([.still("recent", daysAgo: 2)])
    await rig.space.check()
    #expect(rig.space.state == .nothing(notProven: 0))
  }

  @Test func aRefusingServerFailsWithItsSentenceAndOffersNothing() async throws {
    let rig = try await SpaceRig([.still("old", daysAgo: 35)])
    let space = SpaceController(
      parts: SpaceParts(
        backup: try rig.refusingBackup(), scanner: rig.rig.controller.parts.scanner, deleter: rig.deleter,
        settings: rig.settings, clock: { SpaceRig.now }))
    await space.check()
    guard case .failed(let sentence) = space.state else {
      Issue.record("expected failed, got \(space.state)")
      return
    }
    #expect(!sentence.isEmpty)
    #expect(rig.deleter.calls.isEmpty)
  }

  @Test func theOfferGoesToThePhoneInBatchesOfFiveHundredAndTheCoreForgetsWhatWentWithTheResultRecorded() async throws {
    let assets = (0..<501).map { LibraryAsset.still("p\($0)", daysAgo: 35) }
    let rig = try await SpaceRig(assets)
    await rig.space.check()
    let offer = try #require(ready(rig.space))
    #expect(offer.refs.count == 501)

    await rig.space.deleteOffered()

    #expect(rig.deleter.calls.map(\.count) == [500, 1], "one system call per batch")
    guard case .done(let deleted, let bytes, let declined, _) = rig.space.state else {
      Issue.record("expected done, got \(rig.space.state)")
      return
    }
    #expect((deleted, declined) == (501, false))
    #expect(bytes == offer.bytes)
    #expect(rig.space.log.count == 501 && rig.space.log.bytes == offer.bytes)
    #expect(try rig.rig.backup.freeUpCandidates(createdBeforeMs: Int64.max, after: nil, limit: 10).items.isEmpty)
    // The change history now reports the deletions: freed photos are not "deleted on this iPhone".
    await rig.pass()
    #expect(try rig.rig.backup.deletedOnPhone(after: nil, limit: 10).items.isEmpty)
  }

  @Test func sayingNoToTheSystemKeepsEverythingAndTheNextCheckOffersItAgain() async throws {
    let rig = try await SpaceRig([.still("a", daysAgo: 35), .still("b", daysAgo: 36)])
    rig.deleter.decline(from: 0)
    await rig.space.check()
    await rig.space.deleteOffered()
    guard case .done(let deleted, _, let declined, _) = rig.space.state else {
      Issue.record("expected done, got \(rig.space.state)")
      return
    }
    #expect((deleted, declined) == (0, true))
    #expect(rig.space.log.count == 0)
    await rig.space.check()
    #expect(ready(rig.space)?.refs.count == 2)
  }

  @Test func anAssetAlreadyGoneFromThePhoneIsForgottenNotDeleted() async throws {
    let rig = try await SpaceRig([.still("here", daysAgo: 35), .still("gone", daysAgo: 36)])
    await rig.space.check()
    rig.rig.library.remove("gone", logged: false)
    await rig.space.deleteOffered()
    #expect(rig.deleter.calls == [["here"]])
  }

  // MARK: What changed since the offer

  @Test func aPhotoEditedAfterTheOfferStaysAndTheOthersGo() async throws {
    let rig = try await SpaceRig([.still("same", daysAgo: 35), .still("edited", daysAgo: 36)])
    await rig.space.check()
    #expect(ready(rig.space)?.refs.count == 2)
    rig.rig.library.edit("edited")

    await rig.space.deleteOffered()

    #expect(rig.deleter.calls == [["same"]], "the system is not asked for the edited one")
    #expect(rig.rig.library.allIdentifiers() == ["edited"])
    guard case .done(1, _, false, let notProven) = rig.space.state else {
      Issue.record("expected done, got \(rig.space.state)")
      return
    }
    #expect(notProven == 1)
  }

  @Test func whenEveryOfferedPhotoWasEditedTheSystemIsNotAskedAtAll() async throws {
    let rig = try await SpaceRig([.still("edited", daysAgo: 35)])
    await rig.space.check()
    rig.rig.library.edit("edited")
    await rig.space.deleteOffered()
    #expect(rig.deleter.calls.isEmpty)
    #expect(rig.space.state == .nothing(notProven: 1))
  }

  @Test func eachBatchIsProvedRightBeforeItIsDeleted() async throws {
    let rig = try await SpaceRig((0..<501).map { .still("p\($0)", daysAgo: 35) })
    await rig.space.check()
    let last = try #require(ready(rig.space)?.refs.last)
    let edited = try #require((0..<501).map { "p\($0)" }.first { LibraryScanner.localRef(of: $0) == last })
    // The person edits a photo of the second batch while the system asks about the first.
    let library = rig.rig.library
    rig.deleter.during(call: 0) { library.edit(edited) }

    await rig.space.deleteOffered()

    #expect(rig.deleter.calls.map(\.count) == [500])
    #expect(library.allIdentifiers() == [edited])
  }

  @Test func aPhotoEditedBeforeTheCheckIsNotOffered() async throws {
    let rig = try await SpaceRig([.still("same", daysAgo: 35), .still("edited", daysAgo: 36)])
    rig.rig.library.edit("edited")
    await rig.space.check()
    #expect(ready(rig.space)?.refs == refs(["same"]))
  }

  @Test func comingBackToTheAppDropsTheOfferAndMakesItAgain() async throws {
    let rig = try await SpaceRig([.still("a", daysAgo: 35), .still("b", daysAgo: 36)])
    await rig.space.check()
    #expect(ready(rig.space)?.refs.count == 2)
    rig.rig.library.edit("b")
    await rig.space.becameActive()
    #expect(ready(rig.space)?.refs == refs(["a"]))
  }

  @Test func comingBackFromTheSystemsQuestionDoesNotDisturbTheDeletion() async throws {
    let rig = try await SpaceRig([.still("a", daysAgo: 35)])
    await rig.space.check()
    let space = rig.space
    rig.deleter.during(call: 0) { Task { @MainActor in await space.becameActive() } }
    await rig.space.deleteOffered()
    guard case .done(1, _, false, 0) = rig.space.state else {
      Issue.record("expected done, got \(rig.space.state)")
      return
    }
    await rig.space.becameActive()
    guard case .done = rig.space.state else {
      Issue.record("the result stays, got \(rig.space.state)")
      return
    }
  }

  // MARK: A deletion that does not come to its end

  @Test func aBatchThatFailsLeavesTheEarlierOnesRecorded() async throws {
    let rig = try await SpaceRig((0..<501).map { .still("p\($0)", daysAgo: 35) })
    await rig.space.check()
    rig.deleter.fail(from: 1)

    await rig.space.deleteOffered()

    guard case .failed = rig.space.state else {
      Issue.record("expected failed, got \(rig.space.state)")
      return
    }
    #expect(rig.space.log.count == 500)
    await rig.pass()
    #expect(
      try rig.rig.backup.deletedOnPhone(after: nil, limit: 10).items.isEmpty,
      "what the app removed is not offered for the library's trash")
  }

  @Test func anAppKilledAfterTheSystemDeletedDoesNotOfferTheLibrarysCopyForTheTrash() async throws {
    let rig = try await SpaceRig([.still("freed", daysAgo: 35), .still("mine", daysAgo: 3)])
    await rig.space.check()
    rig.deleter.fail(from: 0, deleting: true)
    await rig.space.deleteOffered()
    rig.rig.library.remove("mine")

    await rig.pass()

    let asked = try rig.rig.backup.deletedOnPhone(after: nil, limit: 10).items
    #expect(asked.map(\.localRef) == refs(["mine"]), "only what the person deleted")
  }

  @Test func aDeletionTheAppWasKilledInIsSettledBeforeTheNextOne() async throws {
    let rig = try await SpaceRig(["freed", "failed", "next", "mine"].map { .still($0, daysAgo: 35) })
    let backup = rig.rig.backup
    let phone = PhoneDeleter(backup: backup, scanner: rig.rig.controller.parts.scanner, deleter: rig.deleter)
    let delete = { (identifier: String) in
      try await phone.delete(refs([identifier]), proving: false) { _ = try backup.forget(localRefs: $0.gone) }
    }
    rig.deleter.fail(from: 0, deleting: true)
    await #expect(throws: FakeDeleter.Failure.self) { try await delete("freed") }
    rig.deleter.fail(from: 1)
    await #expect(throws: FakeDeleter.Failure.self) { try await delete("failed") }
    #expect(try backup.freeing() == refs(["failed"]), "the one that is gone is settled, with no backup pass between")
    rig.deleter.fail(from: .max)
    #expect(try await delete("next").deleted == refs(["next"]))
    #expect(try backup.freeing().isEmpty)
    rig.rig.library.remove("mine")
    rig.rig.library.remove("failed")

    await rig.pass()

    let asked = try backup.deletedOnPhone(after: nil, limit: 10).items
    #expect(Set(asked.map(\.localRef)) == Set(refs(["mine", "failed"])), "only what the person deleted")
  }
}
