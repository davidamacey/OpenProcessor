import Foundation
@preconcurrency import OPPhoneCore
import Observation
import Synchronization
import Testing

@testable import Cropwright

/// Pause backup: the switch outlives the app, a paused app starts no pass, pausing cancels the uploads
/// under way and keeps them queued for Resume, and Back up now asks first when it would send a lot.
@MainActor
@Suite struct PauseTests {
  @Test func theSwitchIsOffByDefaultAndStoredUnderItsStableName() {
    let (defaults, suite) = makeDefaults()
    defer { defaults.removePersistentDomain(forName: suite) }
    let settings = DeviceSettings(defaults: defaults)
    #expect(!settings.backupPaused)
    defaults.set(true, forKey: "backup_paused")
    #expect(settings.backupPaused)
    settings.forget()
    #expect(!settings.backupPaused, "signing out leaves nothing paused")
    #expect(!settings.reported().keys.contains("backup_paused"))
  }

  @Test func aPausedAppStartsNoPassFromAnyTrigger() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.pause()
    for trigger in [BackupTrigger.appOpen, .now, .refresh, .fullScan] {
      await rig.controller.run(trigger)
    }
    #expect(rig.controller.phase == .idle)
    #expect(rig.library.scopeReads == 0)
    #expect(rig.uploader.keys.isEmpty)
    #expect(try rig.backup.status().waiting == 0)
  }

  @Test func theSwitchSurvivesARestart() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.pause()
    #expect(rig.controller.isPaused)
    let restarted = BackupController(parts: rig.controller.parts)
    #expect(restarted.isPaused, "a new launch reads the stored switch")
    restarted.resume()
    #expect(!BackupController(parts: rig.controller.parts).isPaused)
  }

  @Test func pausingCancelsTheUploadsUnderWayAndKeepsThemQueued() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .live("L/L0/001")])
    await rig.controller.run(.now)
    #expect(rig.uploader.keys.count == 2, "the two stills; the clip waits for its still")
    #expect(try rig.queued().isEmpty, "in flight with the session")

    await rig.controller.pause()
    #expect(rig.uploader.keys.isEmpty, "the session's tasks were cancelled")
    #expect(try rig.queued().count == 2, "back in the queue, not dropped")
    #expect(try rig.backup.failures(after: nil, limit: 10).items.isEmpty, "a pause is not a failure")
    #expect(try rig.backup.status().failed == 0)
  }

  @Test func resumeContinuesFromTheQueue() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    await rig.controller.run(.now)
    await rig.controller.pause()
    await rig.controller.run(.now)
    #expect(rig.uploader.keys.isEmpty, "paused: nothing is sent")

    rig.controller.resume()
    #expect(!rig.controller.isPaused)
    await rig.controller.run(.now)
    #expect(rig.uploader.keys.count == 2)
    #expect(try rig.backup.failures(after: nil, limit: 10).items.isEmpty)
  }

  @Test func pausingWhileAPassRunsStopsThatPass() async throws {
    let rig = try BackupRig((0..<30).map { .still("A/L0/\($0)") })
    var asked = false
    await rig.controller.run(.now) { _ in
      guard !asked else { return }
      asked = true
      Task { @MainActor in await rig.controller.pause() }
    }
    #expect(rig.controller.phase == .stopped)
    #expect(rig.controller.isPaused)
    #expect(rig.uploader.keys.isEmpty)
  }

  @Test func aCancelledUploadTaskIsNotAFailure() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.now)
    let key = try #require(rig.uploader.keys.first)
    let session = UploadSession(ledger: CoreLedger(backup: rig.backup), exporter: rig.exporter)
    session.finished(
      task: 3, description: UploadSession.description(of: try rig.sent(key)), response: nil,
      error: URLError(.cancelled))
    #expect(try rig.backup.failures(after: nil, limit: 10).items.isEmpty)
    #expect(rig.exporter.holds(key), "the file stays for the next try")
    session.finished(
      task: 4, description: UploadSession.description(of: try rig.sent(key)), response: nil,
      error: URLError(.networkConnectionLost))
    #expect(try rig.backup.failures(after: nil, limit: 10).items.count == 1, "a lost connection still is one")
  }

  @Test func aLargeBackUpNowAsksFirstWithTheCount() async throws {
    let few = try BackupRig((0..<5).map { .still("A/L0/\($0)") })
    #expect(await few.controller.pendingEstimate() == 5)
    #expect(!BackupController.needsConfirmation(pending: 5))

    let many = try BackupRig((0..<150).map { .still("B/L0/\($0)") })
    let pending = await many.controller.pendingEstimate()
    #expect(pending == 150)
    #expect(BackupController.needsConfirmation(pending: pending))
    #expect(!BackupController.needsConfirmation(pending: BackupController.confirmAbove - 1))
    #expect(BackupController.needsConfirmation(pending: BackupController.confirmAbove))
  }

  @Test func theEstimateCountsWhatIsWaitingAndWhatIsNotListedYet() {
    let status = BackupStatus(backedUp: 90, onServer: 0, waiting: 40, failed: 10)
    #expect(BackupController.pending(assets: 300, status: status) == 40 + 160)
    #expect(BackupController.pending(assets: 100, status: status) == 40, "never negative")
    #expect(BackupController.pending(assets: 100, status: nil) == 100, "nothing is known yet")
  }

  @Test func filesTheServerHoldsAndIsStillProcessingAreKnownNotPending() {
    let status = BackupStatus(backedUp: 60, onServer: 30, waiting: 40, failed: 10)
    #expect(BackupController.pending(assets: 300, status: status) == 40 + 160)
  }

  @Test func anEstimateOfAScopeCountsOnlyItsAssets() async throws {
    let rig = try BackupRig((0..<150).map { .still("C/L0/\($0)") })
    rig.library.putInAlbum("Trips", Set((0..<10).map { "C/L0/\($0)" }))
    rig.controller.choose(.albums(["Trips"]))
    #expect(await rig.controller.pendingEstimate() == 10)
  }

  // MARK: Two runs

  /// A second run may start while the first sends its last report; the end of the first must leave it stoppable.
  /// Answers the second run, held in the read of a file, and the ticks of the first are over.
  private func secondRunHeldAfterTheFirstEnded(_ rig: BackupRig) async throws -> Task<Void, Never> {
    let controller = rig.controller
    let second = Mutex<Task<Void, Never>?>(nil)
    // The tick of the first pass comes right before its report.
    withObservationTracking {
      _ = controller.libraryTick
    } onChange: {
      let run = Task { @MainActor in
        #expect(controller.phase == .finished)
        rig.library.add(.still("B/L0/001"))
        rig.writer.hold()
        await controller.run(.now)
      }
      second.withLock { $0 = run }
    }
    await controller.run(.now)
    #expect(await eventually { rig.writer.isWaiting }, "the second run reads its file")
    #expect(controller.phase == .running)
    return try #require(second.withLock { $0 })
  }

  @Test func pausingStopsARunThatStartedWhileTheOneBeforeItSentItsReport() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    let second = try await secondRunHeldAfterTheFirstEnded(rig)
    await rig.controller.pause()
    rig.writer.release()
    await second.value
    #expect(rig.controller.phase == .stopped)
    #expect(rig.uploader.keys.isEmpty, "nothing is handed over after the pause")
  }

  @Test func aPassStopsOnceItsLibraryIsLeftWhicheverTokenItHolds() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    rig.library.holdListing()
    let pass = Task { await rig.controller.run(.now) }
    #expect(await eventually { rig.library.isListing })
    rig.controller.isShutDown = true
    rig.library.releaseListing()
    await pass.value
    #expect(rig.controller.phase == .stopped)
    #expect(try rig.listed().isEmpty)
  }
}
