import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// A backup that starts when albums are chosen and tells the truth while it runs: the files handed to the session
/// are counted, a refusal is a failure with the server's sentence and a back-off, and a Live Photo's clip goes
/// once the server accepted its still.
@MainActor
@Suite struct BackupProgressTests {
  /// The core's first retry wait, in seconds (`BACKOFF_BASE_SECS`).
  private static let firstBackoff: Int64 = 30
  private static let refusal = Data(
    #"{"detail":{"error":"photo_withheld","message":"This photo is not available to phones."}}"#.utf8)

  private func answer(_ rig: BackupRig, _ key: ResourceKey, status: UInt16, body: Data = Data()) throws {
    _ = try CoreLedger(backup: rig.backup).answered(
      key, status: status, headers: [HttpHeader(name: "OP-Result", value: "ingested")], body: body,
      now: Int64(Date().timeIntervalSince1970))
  }

  @Test func choosingAlbumsStartsAPassOnceTheChoosingPaused() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    rig.library.putInAlbum("trips", ["B/L0/001"])
    rig.library.putInAlbum("garden", ["A/L0/001"])
    rig.controller.choose(.albums(["trips"]))
    rig.controller.choose(.albums(["trips", "garden"]))
    #expect(await eventually { rig.starts.count == 1 }, "one pass for two choices in a row")
    rig.controller.choose(.albums(["trips", "garden"]))
    try await Task.sleep(for: .milliseconds(150))
    #expect(rig.starts.count == 1, "the same choice again starts nothing")
  }

  @Test func transfersInFlightAreCountedAndNeverReadAsWaitingForIOS() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    await rig.controller.run(.appOpen)
    #expect(rig.controller.activity == .sending(done: 0, total: 2))
    #expect((rig.controller.status?.waiting ?? 0) > 0)
    #expect(rig.controller.reason == nil, "the files are on their way: iOS has deferred nothing")

    let first = try #require(rig.uploader.keys.first)
    try answer(rig, first, status: 201)
    rig.controller.uploadEnded(.accepted)
    #expect(rig.controller.activity == .sending(done: 1, total: 2))
    #expect(rig.controller.reason == nil)
  }

  @Test func nothingInFlightWithWorkLeftIsWaitingForIOS() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.runWithoutUploading()
    rig.controller.refreshStatus()
    #expect(rig.controller.activity == nil)
    #expect(rig.controller.reason == .waitingForSystem)
  }

  @Test func aRefusedUploadIsFailedWithTheServersSentenceAndWaitsOutItsBackOff() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    let key = try #require(rig.uploader.keys.first)
    try answer(rig, key, status: 409, body: Self.refusal)
    rig.controller.uploadEnded(.failed)

    #expect(rig.controller.status?.failed == 1, "the count moved without another pass")
    #expect(rig.controller.transfers.failed == 1)
    #expect(
      rig.controller.failures.map(FailureWords.sentence(of:)) == ["This photo is not available to phones."])
    let now = Int64(Date().timeIntervalSince1970)
    #expect(try rig.backup.dueUploads(now: now, limit: 10).isEmpty, "not tried again at once")
    #expect(
      try rig.backup.dueUploads(now: now + Self.firstBackoff + 5, limit: 10).count == 1,
      "tried again after the first back-off")
  }

  @Test func aLiveClipGoesOnceItsStillWasAccepted() async throws {
    let rig = try BackupRig([.live("L/L0/001")])
    await rig.controller.run(.appOpen)
    #expect(rig.uploader.keys.map(\.kind) == [.photo], "the clip waits for its still")
    let still = try #require(rig.uploader.keys.first)
    try answer(rig, still, status: 201)
    rig.controller.uploadEnded(.accepted)
    #expect(await eventually { rig.uploader.keys.map(\.kind) == [.photo, .pairedVideo] })
    #expect(rig.controller.activity == .sending(done: 1, total: 2))
  }

  @Test func theLastTransferEndingSettlesTheRoundAndTellsThePhotosTab() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    let before = rig.controller.libraryTick
    let key = try #require(rig.uploader.keys.first)
    try answer(rig, key, status: 201)
    rig.controller.uploadEnded(.accepted)
    #expect(await eventually { rig.controller.libraryTick > before + 1 && rig.controller.activity == nil })
    #expect(rig.controller.tracker.lastReported != nil, "the server heard of the settled round")
  }
}
