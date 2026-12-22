import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// Leaving a library: what is under way is ended or waited for, never for longer than the bound, and nothing is
/// written or sent afterwards.
@MainActor
@Suite struct BackupLeavingTests {
  /// Lets whatever is under way come to its end.
  private func settle() async throws {
    try await Task.sleep(for: .milliseconds(300))  // settle: a pass that should not start would have by now
  }

  @Test func shuttingDownWaitsForThePassAndNothingMoreIsWrittenOrSent() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    rig.writer.hold(cancellable: false)
    let pass = Task { await rig.controller.run(.now) }
    #expect(await eventually { rig.writer.isWaiting })
    var left = false
    let leaving = Task {
      await rig.controller.shutDown()
      left = true
    }
    try await settle()
    #expect(!left, "the file being read is waited for")
    rig.writer.release()
    await leaving.value
    await pass.value

    #expect(rig.uploader.keys.isEmpty)
    #expect(rig.writer.writes.count == 1, "no further file is read")
    let reported = rig.controller.tracker.lastReported
    await rig.controller.report(CancelToken())
    await rig.controller.run(.now)
    try await settle()
    #expect(rig.controller.tracker.lastReported == reported)
    #expect(rig.uploader.keys.isEmpty)
  }

  @Test func shuttingDownEndsAReadThatCanBeCancelledAndRecordsNoFailure() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    rig.writer.hold()
    let pass = Task { await rig.controller.run(.now) }
    #expect(await eventually { rig.writer.isWaiting })
    var left = false
    let leaving = Task {
      await rig.controller.shutDown()
      left = true
    }
    #expect(await eventually { left }, "the read is cancelled, not waited for")
    rig.writer.release()
    await leaving.value
    await pass.value
    #expect(rig.writer.writes.isEmpty)
    #expect(try rig.toExport().count == 2, "a cancelled read is no failed attempt")
  }

  @Test func aReadThatCannotBeCancelledDoesNotHoldUpLeavingForLong() async throws {
    let rig = try BackupRig([.still("A/L0/001")], leaveBound: .milliseconds(200))
    rig.writer.hold(cancellable: false)
    let pass = Task { await rig.controller.run(.now) }
    #expect(await eventually { rig.writer.isWaiting })
    var left = false
    let leaving = Task {
      await rig.controller.shutDown()
      left = true
    }
    #expect(await eventually { left })
    #expect(rig.writer.isWaiting, "the read is still under way")
    rig.writer.release()
    await leaving.value
    await pass.value
    #expect(rig.uploader.keys.isEmpty)
    #expect(rig.controller.tracker.lastBackup == nil)
  }

  /// A listing takes no cancel and can end after the library was left (at once for Sign out anyway and Connect again,
  /// which do not wait). The folder may by then be the next backup's: a change token saved there would make it read
  /// "no changes" over an empty store, and date a backup that holds nothing.
  @Test func aListingThatEndsAfterLeavingGivesNothingAndSavesNoToken() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    rig.library.holdListing()
    let pass = Task { await rig.controller.run(.now) }
    #expect(await eventually { rig.library.isListing })
    rig.controller.end()
    rig.library.releaseListing()
    await pass.value
    #expect(!FileManager.default.fileExists(atPath: rig.history.file.path))
    #expect(try rig.listed().isEmpty)
    #expect(rig.controller.tracker.lastBackup == nil)
  }

  @Test func albumsChosenWhileTheLibraryIsListedLeaveNoTokenSoTheyAreListedNext() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    rig.library.holdListing()
    let pass = Task { await rig.controller.run(.now) }
    #expect(await eventually { rig.library.isListing })
    rig.controller.choose(.albums(["holidays"]))
    rig.library.releaseListing()
    await pass.value
    #expect(!FileManager.default.fileExists(atPath: rig.history.file.path))
    #expect(rig.starts.count == 1, "one more pass is asked for")
  }

  /// A report left to the core's retries could land after the old library forgot this iPhone and add its row again;
  /// a later Forget of that row would end the key in use.
  @Test func shuttingDownCancelsTheHeartbeatsReport() async throws {
    let server = try await RefusingServer.start(answers: false)
    defer { server.stop() }
    let rig = try BackupRig(server: server.address, leaveBound: .milliseconds(200))
    let beat = Task { await Heartbeat(controller: rig.controller).beatIfDue() }
    #expect(await eventually { !server.requests.isEmpty })
    await rig.controller.shutDown()
    #expect(await eventually { !rig.controller.reporting }, "cancelled, not left to the retries")
    server.stop()
    _ = await beat.value
  }

  @Test func shuttingDownCancelsThePulsesReport() async throws {
    let server = try await RefusingServer.start(answers: false)
    defer { server.stop() }
    let rig = try BackupRig(server: server.address, leaveBound: .milliseconds(200))
    rig.controller.startPulse()
    #expect(await eventually { !server.requests.isEmpty })
    await rig.controller.shutDown()
    #expect(await eventually { !rig.controller.reporting }, "cancelled, not left to the retries")
    server.stop()
  }

  @Test func aReportThatGetsNoAnswerDoesNotHoldUpLeavingForLong() async throws {
    let server = try await RefusingServer.start(answers: false)
    defer { server.stop() }
    let rig = try BackupRig(server: server.address, leaveBound: .milliseconds(200))
    let report = Task { await rig.controller.report(CancelToken()) }
    #expect(await eventually { !server.requests.isEmpty })
    var left = false
    let leaving = Task {
      await rig.controller.shutDown()
      left = true
    }
    #expect(await eventually { left })
    server.stop()
    await leaving.value
    await report.value
  }
}
