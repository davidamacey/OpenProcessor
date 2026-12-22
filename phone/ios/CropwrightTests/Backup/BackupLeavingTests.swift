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
