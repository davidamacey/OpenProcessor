import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// A backup over its whole life: it goes on past the export budget, resumes when the network comes back, asks to
/// connect again when the server refuses the key, and once shut down writes and sends nothing more.
@MainActor
@Suite struct BackupLifecycleTests {
  private static let offline = PathSnapshot(satisfied: false, constrained: false, expensive: false)
  private static let wifi = PathSnapshot(satisfied: true, constrained: false, expensive: false)

  /// Lets whatever is under way come to its end.
  private func settle() async throws {
    try await Task.sleep(for: .milliseconds(300))  // settle: a pass that should not start would have by now
  }

  @Test func oneRunGoesOnUntilEverythingPastTheExportBudgetIsSent() async throws {
    let rig = try BackupRig((0..<5).map { .still("A/L0/\($0)") }, budgetBytes: 1, batch: 1)
    await rig.controller.run(.now)
    #expect(rig.uploader.keys.count == 1, "the budget holds one file")
    #expect(rig.controller.lastFinished == nil, "files still wait for export: the backup has not finished")

    var failed: (any Error)?
    let sent = await eventually {
      do { try rig.acceptAll() } catch { failed = error }
      return rig.uploader.everyKey.count == 5 && rig.controller.lastFinished != nil
    }
    #expect(failed == nil)
    #expect(sent, "\(rig.uploader.everyKey.count) of 5 sent")
  }

  @Test func exportsThatAllFailDoNotRunPassAfterPass() async throws {
    let rig = try BackupRig((0..<5).map { .still("B/L0/\($0)") }, budgetBytes: 1, batch: 1)
    rig.writer.failEveryWrite()
    await rig.controller.run(.now)
    try await settle()
    #expect(rig.controller.libraryTick <= 2, "a bounded number of passes")
    #expect(rig.controller.phase == .finished)
  }

  @Test func aBudgetFullOfFilesThatCannotBeSentDoesNotRunPassAfterPass() async throws {
    let rig = try BackupRig((0..<3).map { .still("C/L0/\($0)") }, budgetBytes: 1, batch: 1)
    await rig.controller.run(.now)
    let key = try #require(rig.uploader.keys.first)
    _ = try CoreLedger(backup: rig.backup).failed(
      key, now: Int64(Date().timeIntervalSince1970), error: "The connection was lost.")
    rig.uploader.finish(key)
    rig.controller.uploadEnded(key, .failed)
    try await settle()
    let ticks = rig.controller.libraryTick
    try await settle()
    #expect(rig.controller.libraryTick == ticks, "no pass follows the one that moved nothing")
    #expect(rig.uploader.everyKey.count == 1)
  }

  @Test func anAutomaticPassInLowPowerModeIsNotFollowedByAnother() async throws {
    let rig = try BackupRig((0..<3).map { .still("D/L0/\($0)") }, budgetBytes: 1, batch: 1)
    rig.lowPower.set(true)
    await rig.controller.run(.refresh)
    try await settle()
    #expect(rig.writer.writes.count == 1)
    #expect(rig.uploader.keys.isEmpty)
  }

  @Test func aNetworkThatComesBackAfterAPassTriedToSendIsFollowedByOneMorePass() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    rig.path.set(Self.offline)
    try await settle()
    var returned = false
    await rig.controller.run(.appOpen) { share in
      // 75 is reported once the pass is past its upload step.
      guard share == 75, !returned else { return }
      returned = true
      rig.path.set(Self.wifi)
    }
    #expect(returned)
    #expect(await eventually { rig.uploader.keys.count == 1 })
    try await settle()
    #expect(rig.controller.libraryTick == 2, "the pass under way and one more")
  }

  @Test func theNetworkComingBackStartsOnePass() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    rig.path.set(Self.offline)
    await rig.controller.run(.appOpen)
    try await settle()
    let passes = rig.controller.libraryTick
    #expect(rig.uploader.keys.isEmpty)

    rig.path.set(Self.wifi)
    #expect(await eventually { rig.uploader.keys.count == 1 })
    rig.path.set(Self.wifi)
    try await settle()
    #expect(rig.controller.libraryTick == passes + 1, "exactly one pass")
  }

  @Test func theSwitchThatAllowsTheNetworkStartsOnePass() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    rig.path.set(PathSnapshot(satisfied: true, constrained: false, expensive: true))
    await rig.controller.run(.appOpen)
    try await settle()
    let passes = rig.controller.libraryTick
    #expect(rig.uploader.keys.isEmpty, "Wi-Fi only holds it back")

    rig.defaults.set(true, forKey: DeviceSettings.Key.cellular)
    rig.defaults.set(false, forKey: DeviceSettings.Key.wifiOnly)
    #expect(await eventually { rig.uploader.keys.count == 1 })
    try await settle()
    #expect(rig.controller.libraryTick == passes + 1, "exactly one pass")
  }

  @Test func aPausedBackupDoesNotStartWhenTheNetworkComesBack() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.runWithoutUploading()
    rig.path.set(Self.offline)
    await rig.controller.pause()
    let passes = rig.controller.libraryTick
    rig.path.set(Self.wifi)
    try await settle()
    #expect(rig.controller.libraryTick == passes)
    #expect(rig.uploader.keys.isEmpty)
  }

  @Test func aNetworkThatComesBackDuringAFailingPassIsFollowedByOneMorePass() async throws {
    let rig = try BackupRig([.still("A/L0/001")], scenario: .offline)
    rig.path.set(Self.offline)
    try await settle()
    var returned = false
    await rig.controller.run(.appOpen) { share in
      // 10 is reported once the library is listed, before the pass asks the server anything.
      guard share == 10, !returned else { return }
      returned = true
      rig.path.set(Self.wifi)
    }
    try await settle()
    #expect(returned)
    guard case .failed = rig.controller.phase else {
      Issue.record("the pass did not fail: \(rig.controller.phase)")
      return
    }
    #expect(rig.controller.libraryTick == 2, "the failed pass and one more")
  }

  @Test func aFileWaitingOutItsBackOffKeepsTheLastBackupWhereItWas() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    rig.defaults.set(false, forKey: DeviceSettings.Key.icloudOriginals)
    rig.writer.onlyInICloud("A/L0/001")
    await rig.controller.run(.now)
    #expect(rig.controller.phase == .finished)
    #expect(try rig.toExport().isEmpty, "it waits out its back-off")
    #expect(rig.controller.lastFinished == nil)
    #expect(rig.controller.tracker.lastBackup == nil)
  }

  @Test func filesStillQueuedKeepTheLastBackupWhereItWas() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    rig.controller.tracker.failed("The last pass failed.")
    await rig.runWithoutUploading()
    #expect(try rig.queued().count == 1)
    #expect(rig.controller.lastFinished == nil)
    #expect(rig.controller.tracker.lastError == nil, "the pass itself went well")
  }

  @Test func aRoundSettlesWhenWhatBecameDueCannotBeHandedOver() async throws {
    let rig = try BackupRig([.live("L/L0/001")])
    await rig.controller.run(.appOpen)
    #expect(rig.uploader.keys.map(\.kind) == [.photo])
    rig.uploader.refuse(.pairedVideo)
    let ticks = rig.controller.libraryTick
    try rig.acceptAll()
    #expect(await eventually { rig.controller.tracker.lastError != nil })
    #expect(rig.controller.libraryTick == ticks + 2, "the upload's end and the settling of the round")
  }

  @Test func twoAsksForAnAssetNotListedShareOneReadOfTheLibrary() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    let ref = LibraryScanner.localRef(of: "A/L0/001")
    let controller = rig.controller
    async let first = controller.identifier(of: ref)
    async let second = controller.identifier(of: ref)
    let found = await [first, second]
    #expect(found == ["A/L0/001", "A/L0/001"])
  }

  @Test func aKeyTheServerRefusesAsksToConnectAgain() async throws {
    let server = try await RefusingServer.start()
    defer { server.stop() }
    let rig = try BackupRig([.still("A/L0/001")], server: server.address)
    #expect(!rig.controller.needsReconnect)
    await rig.controller.run(.now)
    #expect(rig.controller.needsReconnect)
  }

  @Test func onlyAChangeOfLibraryAsksTheServerToKeepTheKey() async throws {
    let server = try await RefusingServer.start()
    defer { server.stop() }
    let url = try #require(URL(string: server.address))
    let directory = HTTPServerDirectory(trust: ServerTrust())
    for keepKey in [true, false] {
      try? await directory.forgetDevice(
        server: url, secret: "op_key", library: "family", deviceID: "device-1", keepKey: keepKey)
    }
    let path = "DELETE /curation/projects/family/library/phone/devices/device-1"
    #expect(server.requests == [path + "?keep_key=true HTTP/1.1", path + " HTTP/1.1"])
  }

  @Test func aReportTheServerRefusesAsksToConnectAgain() async throws {
    let server = try await RefusingServer.start()
    defer { server.stop() }
    let rig = try BackupRig(server: server.address)
    await rig.controller.report(CancelToken())
    #expect(rig.controller.needsReconnect)
  }
}
