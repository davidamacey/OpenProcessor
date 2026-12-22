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
    try rig.answer(
      key,
      ServerReply(status: status, headers: [HttpHeader(name: "OP-Result", value: "accepted")], body: body),
      now: Int64(Date().timeIntervalSince1970))
  }

  @Test func nothingStartsUntilTheChoiceIsConfirmedAndTheConfirmedChoiceStartsOnePass() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    rig.library.putInAlbum("trips", ["B/L0/001"])
    rig.library.putInAlbum("garden", ["A/L0/001"])
    #expect(rig.starts.count == 0, "a rig that only reads the estimate sends nothing")
    _ = await rig.controller.estimate(in: .albums(["trips"]))
    #expect(rig.starts.count == 0, "asking how big a choice is starts nothing")
    #expect(rig.controller.scope == .everything, "and keeps the old choice")

    rig.controller.choose(.albums(["trips"]))
    #expect(rig.starts.count == 1)
    rig.controller.choose(.albums(["trips"]))
    #expect(rig.starts.count == 1, "the same choice again starts nothing")
    rig.controller.choose(.albums(["trips", "garden"]))
    #expect(rig.starts.count == 2)
  }

  @Test func transfersInFlightAreCountedAndNeverReadAsWaitingForIOS() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    await rig.controller.run(.appOpen)
    #expect(rig.controller.activity == .sending(done: 0, total: 2))
    #expect((rig.controller.status?.waiting ?? 0) > 0)
    #expect(rig.controller.reason == nil, "the files are on their way: iOS has deferred nothing")

    let first = try #require(rig.uploader.keys.first)
    try answer(rig, first, status: 201)
    rig.controller.uploadEnded(first, .accepted)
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
    rig.controller.uploadEnded(key, .failed)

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
    rig.controller.uploadEnded(still, .accepted)
    #expect(await eventually { rig.uploader.keys.map(\.kind) == [.photo, .pairedVideo] })
    #expect(rig.controller.activity == .sending(done: 1, total: 2))
  }

  @Test func theLastTransferEndingSettlesTheRoundAndTellsThePhotosTab() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    let before = rig.controller.libraryTick
    let key = try #require(rig.uploader.keys.first)
    try answer(rig, key, status: 201)
    rig.controller.uploadEnded(key, .accepted)
    #expect(await eventually { rig.controller.libraryTick > before + 1 && rig.controller.activity == nil })
    #expect(rig.controller.tracker.lastReported != nil, "the server heard of the settled round")
  }

  @Test func anUploadThatEndsWhileTheSessionIsAskedWhatItHoldsIsNotWaitedForForEver() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    let key = try #require(rig.uploader.keys.first)
    rig.uploader.answerInFlightAfter {
      try? answer(rig, key, status: 201)
      rig.uploader.finish(key)
      rig.controller.uploadEnded(key, .accepted)
    }
    await rig.controller.run(.appOpen)
    #expect(await eventually { rig.controller.activity == nil }, "nothing is in flight any more")
    #expect(rig.controller.lastFinished != nil)
  }

  @Test func theReportCarriesTheLivePassState() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    #expect(rig.controller.deviceInfo().passState == .idle)

    await rig.controller.run(.appOpen)
    var info = rig.controller.deviceInfo()
    #expect(info.passState == .running)
    #expect((info.inFlight, info.passTotal) == (2, 2))
    #expect(info.passStartedAt != nil)

    let key = try #require(rig.uploader.keys.first)
    try answer(rig, key, status: 201)
    rig.controller.uploadEnded(key, .accepted)
    info = rig.controller.deviceInfo()
    #expect((info.inFlight, info.passTotal) == (1, 2), "N of M is passTotal - inFlight of passTotal")
  }

  @Test func workTheSystemHoldsBackIsDeferredAndANetworkProblemIsNot() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.runWithoutUploading()
    rig.controller.refreshStatus()
    let info = rig.controller.deviceInfo()
    #expect(info.passState == .deferred)
    #expect((info.inFlight, info.passTotal, info.passStartedAt) == (0, 0, nil), "only a running pass has a total")
    rig.path.set(PathSnapshot(satisfied: false, constrained: false, expensive: false))
    rig.controller.refreshStatus()
    #expect(rig.controller.deviceInfo().passState == .idle, "no network is its own words, not a deferral")
  }

  @Test func theServerHearsOfARunningRoundAtOnceAndThenOftenButNotAfterItEnded() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    var seen = Set<Date>()
    #expect(
      await eventually {
        if let reported = rig.controller.tracker.lastReported { seen.insert(reported) }
        return seen.count >= 3
      }, "reports go on while a file is in flight")

    let key = try #require(rig.uploader.keys.first)
    try answer(rig, key, status: 201)
    rig.controller.uploadEnded(key, .accepted)
    #expect(await eventually { rig.controller.activity == nil })
    try await Task.sleep(for: .milliseconds(200))
    let settled = rig.controller.tracker.lastReported
    try await Task.sleep(for: .milliseconds(250))  // settle: no report may arrive after the round ended
    #expect(rig.controller.tracker.lastReported == settled, "nothing is reported when nothing runs")
    let idle = rig.controller.deviceInfo()
    #expect((idle.passState, idle.inFlight, idle.passTotal, idle.passStartedAt) == (.idle, 0, 0, nil))
  }
}
