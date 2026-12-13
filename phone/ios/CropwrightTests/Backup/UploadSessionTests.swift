import Foundation
@preconcurrency import OPPhoneCore
import Synchronization
import Testing

@testable import Cropwright

/// Uploads: the switches and the path decide whether anything is sent; the session is the same after a
/// relaunch and records in the core an answer that arrived while the app was gone.
@MainActor
@Suite struct UploadSessionTests {
  private let wifi = PathSnapshot(satisfied: true, constrained: false, expensive: false)
  private let lowData = PathSnapshot(satisfied: true, constrained: true, expensive: false)
  private let cellular = PathSnapshot(satisfied: true, constrained: false, expensive: true)

  private func policy(wifiOnly: Bool, cellular: Bool) -> NetworkPolicy {
    let (defaults, suite) = makeDefaults()
    defer { defaults.removePersistentDomain(forName: suite) }
    defaults.set(wifiOnly, forKey: DeviceSettings.Key.wifiOnly)
    defaults.set(cellular, forKey: DeviceSettings.Key.cellular)
    return NetworkPolicy(settings: DeviceSettings(defaults: defaults))
  }

  @Test func theSwitchesAndThePathDecideWhetherToUpload() {
    let wifiOnly = policy(wifiOnly: true, cellular: true)
    #expect(wifiOnly.mayUpload(on: wifi))
    #expect(!wifiOnly.mayUpload(on: cellular))
    #expect(!wifiOnly.mayUpload(on: lowData))
    let anyNetwork = policy(wifiOnly: false, cellular: true)
    #expect(anyNetwork.mayUpload(on: cellular))
    #expect(!anyNetwork.mayUpload(on: lowData))
    #expect(!anyNetwork.mayUpload(on: PathSnapshot(satisfied: false, constrained: false, expensive: false)))
  }

  @Test func aConstrainedNetworkWithWiFiOnlyUploadsNothing() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    rig.path.set(lowData)
    await rig.controller.run(.appOpen)
    #expect(rig.controller.phase == .finished)
    #expect(rig.uploader.keys.isEmpty)
    #expect(try rig.queued().count == 1)
  }

  @Test func eachRequestCarriesTheSwitchesOfThePolicy() {
    let request = UploadRequest(
      url: "https://photos.example.org:4617/phone/v1/uploads/", method: "POST",
      headers: [HttpHeader(name: "OP-Role", value: "original")])
    let url = URL(string: request.url) ?? URL(fileURLWithPath: "/")
    let built = UploadSession.urlRequest(url, request, policy(wifiOnly: true, cellular: false))
    #expect(built.httpMethod == "POST")
    #expect(built.value(forHTTPHeaderField: "OP-Role") == "original")
    #expect(!built.allowsCellularAccess)
    #expect(!built.allowsExpensiveNetworkAccess)
    #expect(!built.allowsConstrainedNetworkAccess)
  }

  @Test func aFileNameThatIsNotAsciiIsLeftOffTheSessionsHeaders() {
    let url = URL(fileURLWithPath: "/")
    func name(_ value: String) -> String? {
      let request = UploadRequest(
        url: "https://photos.example.org:4617/phone/v1/uploads/", method: "POST",
        headers: [HttpHeader(name: "OP-Name", value: value), HttpHeader(name: "OP-Role", value: "original")])
      let built = UploadSession.urlRequest(url, request, policy(wifiOnly: true, cellular: false))
      #expect(built.value(forHTTPHeaderField: "OP-Role") == "original")
      return built.value(forHTTPHeaderField: "OP-Name")
    }
    #expect(name("IMG_1234.HEIC") == "IMG_1234.HEIC")
    #expect(name("Straße.HEIC") == nil, "the library names it from the capture date instead")
  }

  @Test func aPassHandsTheCoresDueUploadsToTheSessionOriginalsFirst() async throws {
    let rig = try BackupRig([.live("L/L0/001")])
    await rig.controller.run(.appOpen)
    // The clip waits until the server accepted its still.
    #expect(rig.uploader.keys.map(\.kind) == [.photo])
    let request = try #require(rig.uploader.sent.withLock { $0.first?.request })
    #expect(request.method == "POST")
    #expect(request.headers.contains { $0.name == "OP-Role" && $0.value == "original" })
    // Started uploads leave the queue; a second pass hands nothing over twice.
    await rig.controller.run(.appOpen)
    #expect(rig.uploader.keys.count == 1)
    let still = try #require(rig.uploader.keys.first)
    _ = try CoreLedger(backup: rig.backup).answered(
      still, status: 201, headers: [HttpHeader(name: "OP-Result", value: "accepted")], body: Data(), now: 1)
    await rig.controller.run(.appOpen)
    #expect(rig.uploader.keys.map(\.kind) == [.photo, .pairedVideo])
    let clip = try #require(rig.uploader.sent.withLock { $0.last?.request })
    #expect(clip.headers.contains { $0.name == "OP-Role" && $0.value == "motion" })
  }

  @Test func aForceQuitLeavesNoUploadStuckInFlight() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    let key = try #require(rig.uploader.keys.first)
    #expect(try rig.queued().isEmpty)

    // The system cancelled the session's tasks and nobody told the core: the next launch holds none.
    rig.uploader.forceQuit()
    #expect(try rig.queued().isEmpty, "the core still calls it in flight")
    await rig.controller.run(.appOpen)
    #expect(rig.uploader.keys == [key])
    #expect(try rig.backup.failures(after: nil, limit: 10).items.isEmpty)
  }

  @Test func anUploadTheSessionStillHoldsIsNotResetByAPass() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    await rig.controller.run(.appOpen)
    #expect(rig.uploader.keys.count == 1)
  }

  @Test func theSessionIsTheSameAfterARelaunch() {
    let configuration = UploadSession.configuration()
    #expect(configuration.identifier == UploadSession.identifier)
    #expect(configuration.sessionSendsLaunchEvents)
    #expect(!configuration.isDiscretionary)
    #expect(!configuration.allowsConstrainedNetworkAccess)
  }

  @Test func aRelaunchRecordsAnAnswerDeliveredWhileTheAppWasGone() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    let key = try #require(rig.uploader.keys.first)
    #expect(rig.exporter.holds(key))

    // The app is gone; the system relaunches it with the session's events.
    let finished = Mutex(false)
    let relaunched = UploadSession(
      ledger: CoreLedger(backup: rig.backup), exporter: rig.exporter,
      onEventsFinished: { finished.withLock { $0 = true } })
    relaunched.received(Data("{}".utf8), task: 7)
    let url = try #require(URL(string: "https://photos.example.org:4617/phone/v1/uploads/7"))
    let response = HTTPURLResponse(
      url: url, statusCode: 200, httpVersion: nil, headerFields: ["op-image-id": "img-7", "OP-Result": "accepted"])
    relaunched.finished(task: 7, description: UploadSession.description(of: key), response: response, error: nil)
    relaunched.urlSessionDidFinishEvents(forBackgroundURLSession: URLSession.shared)

    #expect(!rig.exporter.holds(key))
    #expect(try rig.backup.failures(after: nil, limit: 10).items.isEmpty)
    #expect(try rig.queued().isEmpty)
    #expect(finished.withLock { $0 })
  }

  @Test func aBrokenConnectionKeepsTheFileForTheRetry() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    let key = try #require(rig.uploader.keys.first)
    let session = UploadSession(ledger: CoreLedger(backup: rig.backup), exporter: rig.exporter)
    session.finished(
      task: 1, description: UploadSession.description(of: key), response: nil,
      error: URLError(.networkConnectionLost))
    #expect(rig.exporter.holds(key))
    let failure = try #require(rig.backup.failures(after: nil, limit: 10).items.first)
    #expect(failure.stage == .upload)
    #expect(try rig.queued().map(\.localRef) == [key.localRef])
  }

  @Test func theServerWaitIsTheGapBetweenTheLastByteAndTheFirstByteOfTheAnswer() {
    let sent = Date(timeIntervalSince1970: 1000)
    #expect(ServerWait.milliseconds(requestEnd: sent, responseStart: sent.addingTimeInterval(0.25)) == 250)
    #expect(ServerWait.milliseconds(requestEnd: sent, responseStart: nil) == nil, "no answer yet")
    #expect(ServerWait.milliseconds(requestEnd: nil, responseStart: sent) == nil)
    #expect(ServerWait.milliseconds(requestEnd: sent, responseStart: sent.addingTimeInterval(-1)) == nil)
  }

  @Test func aTaskDescriptionNamesItsResource() {
    let key = ResourceKey(localRef: LibraryScanner.localRef(of: "A/L0/001"), kind: .fullSizeVideo)
    #expect(UploadSession.key(of: UploadSession.description(of: key)) == key)
    #expect(UploadSession.key(of: "not a task of ours") == nil)
    #expect(UploadSession.key(of: nil) == nil)
  }
}
