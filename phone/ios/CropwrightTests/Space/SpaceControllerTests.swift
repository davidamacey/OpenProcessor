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
    guard case .done(let deleted, let bytes, let declined) = rig.space.state else {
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
    guard case .done(let deleted, _, let declined) = rig.space.state else {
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
}
