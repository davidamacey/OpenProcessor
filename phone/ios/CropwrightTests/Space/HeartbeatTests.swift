import Foundation
@preconcurrency import OPPhoneCore
import Synchronization
import Testing

@testable import Cropwright

/// The device report: after each pass, and while the app is open at most once an hour.
@MainActor
@Suite struct HeartbeatTests {
  private final class Clock: Sendable {
    private let value: Mutex<Date>
    init(_ date: Date) { value = Mutex(date) }
    func now() -> Date { value.withLock { $0 } }
    func advance(_ seconds: TimeInterval) { value.withLock { $0 = $0.addingTimeInterval(seconds) } }
  }

  @Test func aPassReportsAndTheHeartbeatThenWaitsAnHour() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    #expect(rig.controller.tracker.lastReported == nil)
    await rig.controller.run(.appOpen)
    let reported = try #require(rig.controller.tracker.lastReported)
    #expect(rig.controller.tracker.stateLabel != nil, "the server's own words for this iPhone")
    #expect(rig.controller.lastFinished == nil, "the file is still on its way")

    let clock = Clock(reported)
    let heartbeat = Heartbeat(controller: rig.controller, clock: { clock.now() })
    #expect(await heartbeat.beatIfDue() == false)
    clock.advance(3599)
    #expect(await heartbeat.beatIfDue() == false)
    clock.advance(2)
    #expect(await heartbeat.beatIfDue() == true, "an hour with no report")
    let second = try #require(rig.controller.tracker.lastReported)
    #expect(second > reported)
    #expect(await heartbeat.beatIfDue() == false, "and then again an hour")
  }

  @Test func aFailedReportWaitsTheSameHourBeforeTryingAgain() async throws {
    let rig = try BackupRig([.still("A/L0/001")], scenario: .offline)
    let clock = Clock(Date())
    let heartbeat = Heartbeat(controller: rig.controller, clock: { clock.now() })
    #expect(await heartbeat.beatIfDue() == true)
    #expect(rig.controller.tracker.lastReported == nil, "nothing reached the server")
    clock.advance(600)
    #expect(await heartbeat.beatIfDue() == false)
    clock.advance(3000)
    #expect(await heartbeat.beatIfDue() == true)
  }

  @Test func theStatusLogKeepsTheLastBackupAndTheServedWordsForTheNextLaunch() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    try rig.acceptAll()
    #expect(await eventually { rig.controller.lastFinished != nil })
    let next = StatusTracker(defaults: rig.defaults)
    #expect(next.lastBackup != nil && next.lastReported != nil)
    #expect(next.stateLabel == rig.controller.tracker.stateLabel)
  }
}
