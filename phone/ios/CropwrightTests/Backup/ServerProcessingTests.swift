import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// A file the server kept and has not finished with is "processing on the server": it is not sent again, not counted as
/// waiting, and the phone looks again after the time the server named, until it is proved or the person pauses.
@MainActor
@Suite struct ServerProcessingTests {
  private func summary(processing: UInt64, recheckAfter: UInt32? = 10, reason: String? = nil) -> VerifySummary {
    VerifySummary(
      asked: processing, kept: 0, requeued: 0, notStored: 0, processing: processing, recheckAfterS: recheckAfter,
      processingReason: reason)
  }

  @Test func filesStillProcessingAskForALookAfterTheWaitTheServerNamed() {
    let held = ServerProcessing(summary(processing: 3, recheckAfter: 60))
    #expect(held.count == 3)
    #expect(held.recheckAfter == .seconds(60))
  }

  @Test func nothingProcessingMeansNoLookAndNoReason() {
    let none = ServerProcessing(summary(processing: 0, recheckAfter: nil, reason: "left over"))
    #expect(none.count == 0)
    #expect(none.recheckAfter == nil)
    #expect(none.reason == nil)
  }

  @Test func aHoldUpIsSaidInTheServersOwnWords() {
    let sentence = "The server's photo engine is not running. Your photos are safe."
    #expect(ServerProcessing(summary(processing: 2, reason: sentence)).reason == sentence)
    #expect(ServerProcessing(summary(processing: 2, reason: "")).reason == nil, "an empty sentence is no reason")
  }

  @Test func theRowSaysHowManyAreOnTheServerAndProcessing() {
    #expect(BackupWords.onServer(count: 1_240) == "1,240 on the server, processing")
  }

  @Test func aVerifyThatFindsFilesProcessingKeepsThemProcessingAndAsksTheSystemToWakeTheApp() async throws {
    let rig = try BackupRig()
    rig.controller.watch(summary(processing: 3, recheckAfter: 10, reason: "busy"))
    #expect(rig.controller.serverProcessing.count == 3)
    #expect(rig.controller.serverProcessing.reason == "busy")
    #expect(rig.refreshes.all == [10])
    rig.controller.stopRecheck()
  }

  @Test func theLookAgainEndsWhenThePersonPauses() async throws {
    let rig = try BackupRig()
    rig.controller.watch(summary(processing: 3))
    #expect(rig.controller.recheck != nil, "the look-again task runs while files process")
    await rig.controller.pause()
    #expect(rig.controller.recheck == nil, "Pause ends it")
  }

  @Test func theLookAgainEndsWhenTheAppGoesToTheBackground() async throws {
    let rig = try BackupRig()
    rig.controller.watch(summary(processing: 3))
    rig.controller.stopRecheck()
    #expect(rig.controller.recheck == nil)
  }

  @Test func aNewPassEndsTheLookAgainAndTheLookAgainStopsOnceNothingProcesses() async throws {
    let rig = try BackupRig(recheckSleep: { _ in })
    rig.controller.watch(summary(processing: 3))
    // The stub server proves everything it is asked about, so the look finds nothing processing and ends.
    for _ in 0..<200 where rig.controller.recheck != nil { try await Task.sleep(for: .milliseconds(25)) }
    #expect(rig.controller.recheck == nil)
    #expect(rig.controller.serverProcessing.count == 0)
  }

  @Test func theRoundIsSettledBeforeTheSystemHearsTheSessionsEventsAreHandled() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    let key = try #require(rig.uploader.keys.first)
    try rig.acceptNamed(key, imageId: "img-1")
    rig.describeQueue.add(key.localRef)
    rig.controller.uploadEnded(key, .accepted)
    await rig.controller.eventsDelivered()
    #expect(rig.controller.stage == .idle)
    #expect(rig.describeQueue.pending().isEmpty, "proved, then described, before the completion handler")
  }
}
