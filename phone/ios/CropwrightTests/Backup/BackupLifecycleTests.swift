import Foundation
import Network
@preconcurrency import OPPhoneCore
import Synchronization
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

  /// The server takes every file in flight and the session says so.
  private func acceptAll(_ rig: BackupRig) throws {
    for key in rig.uploader.keys {
      try rig.acceptNamed(key, imageId: "img-" + key.localRef)
      rig.exporter.remove(key)
      rig.uploader.finish(key)
      rig.controller.uploadEnded(.accepted)
    }
  }

  @Test func oneRunGoesOnUntilEverythingPastTheExportBudgetIsSent() async throws {
    let rig = try BackupRig((0..<5).map { .still("A/L0/\($0)") }, budgetBytes: 1, batch: 1)
    await rig.controller.run(.now)
    #expect(rig.uploader.keys.count == 1, "the budget holds one file")
    #expect(rig.controller.lastFinished == nil, "files still wait for export: the backup has not finished")

    var failed: (any Error)?
    let sent = await eventually {
      do { try acceptAll(rig) } catch { failed = error }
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
    rig.controller.uploadEnded(.failed)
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

  @Test func shuttingDownWaitsForThePassAndNothingMoreIsWrittenOrSent() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    rig.writer.hold()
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

/// A server on the loopback address that answers every request as a server answers a revoked key, and keeps the
/// request lines it was sent.
final class RefusingServer: Sendable {
  private let listener: NWListener
  private let lines: RequestLines
  let address: String

  private init(listener: NWListener, lines: RequestLines, port: UInt16) {
    self.listener = listener
    self.lines = lines
    address = "http://127.0.0.1:\(port)"
  }

  var requests: [String] { lines.all }

  static func start() async throws -> RefusingServer {
    let listener = try NWListener(using: .tcp, on: .any)
    let body = #"{"detail":{"error":"credential_refused","message":"This key was revoked."}}"#
    let head = "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n"
    let answer = Data((head + "Content-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n" + body).utf8)
    let lines = RequestLines()
    listener.newConnectionHandler = { connection in
      connection.start(queue: .global())
      connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { data, _, _, _ in
        lines.add(String(bytes: (data ?? Data()).prefix { $0 != 13 }, encoding: .utf8) ?? "")
        connection.send(content: answer, completion: .contentProcessed { _ in connection.cancel() })
      }
    }
    let ready = AsyncStream<UInt16> { continuation in
      listener.stateUpdateHandler = { state in
        if case .ready = state, let port = listener.port?.rawValue {
          continuation.yield(port)
          continuation.finish()
        }
        if case .failed = state { continuation.finish() }
      }
    }
    listener.start(queue: .global())
    var port: UInt16?
    for await found in ready { port = found }
    return RefusingServer(listener: listener, lines: lines, port: try #require(port))
  }

  func stop() { listener.cancel() }
}

/// The first line of each request, in order.
final class RequestLines: Sendable {
  private let value = Mutex<[String]>([])

  var all: [String] { value.withLock { $0 } }

  func add(_ line: String) { value.withLock { $0.append(line) } }
}
