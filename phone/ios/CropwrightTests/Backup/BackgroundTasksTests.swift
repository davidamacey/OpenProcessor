import Foundation
@preconcurrency import OPPhoneCore
import Synchronization
import Testing

@testable import Cropwright

/// The background passes: what each trigger reads and sends, the progress Back up now reports to the
/// system, a cancelled pass, the descriptions after uploads, and the identifiers Info.plist permits.
/// (The system's own launch of a task cannot be simulated on a simulator: Apple's debugger commands work
/// only on a device, so that is a device check at the gate.)
@MainActor
@Suite struct BackgroundTasksTests {
  @Test func infoPlistPermitsEveryTaskIdentifierAndBothModes() {
    let permitted = Bundle.main.object(forInfoDictionaryKey: "BGTaskSchedulerPermittedIdentifiers") as? [String]
    #expect(
      Set(permitted ?? []) == [
        BackgroundScheduler.refresh, BackgroundScheduler.fullScan, BackgroundScheduler.reading,
        BackgroundScheduler.nowPrefix + "*",
      ])
    #expect(BackgroundScheduler.nowPrefix.hasPrefix(Bundle.main.bundleIdentifier ?? "-"))
    let modes = Bundle.main.object(forInfoDictionaryKey: "UIBackgroundModes") as? [String]
    #expect(Set(modes ?? []).isSuperset(of: ["fetch", "processing"]))
  }

  @Test func theProcessingTaskScansTheWholeScopeDespiteAToken() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.runWithoutUploading()
    await rig.controller.run(.fullScan)
    #expect(rig.library.scopeReads == 2)
  }

  @Test func inLowPowerModeOnlyThePersonsPassUploads() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    rig.lowPower.set(true)
    await rig.controller.run(.refresh)
    #expect(rig.controller.phase == .finished)
    #expect(rig.uploader.keys.isEmpty)
    await rig.controller.run(.now)
    #expect(rig.uploader.keys.count == 1)
  }

  @Test func progressOnlyRisesAndEndsAtTheWhole() async throws {
    let rig = try BackupRig([.edited("E/L0/001"), .live("L/L0/001")])
    let shares = Mutex<[Int64]>([])
    await rig.controller.run(.now) { share in shares.withLock { $0.append(share) } }
    let seen = shares.withLock { $0 }
    #expect(seen.last == 100)
    #expect(zip(seen, seen.dropFirst()).allSatisfy { $0 < $1 })
  }

  @Test func aCancelledPassStopsAndTheNextOneGoesOn() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    let cancel = CancelToken()
    cancel.cancel()
    await rig.controller.run(.now, cancel: cancel)
    #expect(rig.controller.phase == .stopped)
    #expect(rig.uploader.keys.isEmpty)
    await rig.controller.run(.now)
    #expect(rig.controller.phase == .finished)
    #expect(rig.uploader.keys.count == 1)
  }

  @Test func acceptedUploadsWaitForTheirDescriptionUntilThePassSendsIt() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.now)
    let key = try #require(rig.uploader.keys.first)
    let accepted = Mutex<[ResourceKey]>([])
    let queue = rig.describeQueue
    let session = UploadSession(
      ledger: CoreLedger(backup: rig.backup), exporter: rig.exporter,
      onEnded: { key, end in
        guard end == .accepted else { return }
        accepted.withLock { $0.append(key) }
        queue.add(key.localRef)
      })
    let url = try #require(URL(string: "https://photos.example.org:4617/phone/v1/uploads/1"))
    let response = HTTPURLResponse(
      url: url, statusCode: 201, httpVersion: nil, headerFields: ["OP-Result": "accepted", "OP-Image-Id": "img-1"])
    session.finished(
      task: 1, description: UploadSession.description(of: try rig.sent(key)), response: response, error: nil)
    #expect(accepted.withLock { $0 } == [key])
    #expect(rig.describeQueue.pending() == [key.localRef])

    await rig.controller.run(.appOpen)
    #expect(rig.controller.phase == .finished)
    #expect(rig.describeQueue.pending().isEmpty)
  }

  @Test func aDescriptionCarriesWhatPhotoKitKnows() {
    let details = AssetDetails(
      identifier: "A/L0/001", created: LibraryAsset.day, latitude: 48.85, longitude: 2.35, altitude: 35,
      favourite: true, albums: ["Trips"])
    let description = LibraryScanner.description(of: details, ref: "ref-a")
    #expect(description.localRef == "ref-a")
    #expect(description.takenUtc == LibraryAsset.day.formatted(.iso8601))
    #expect(description.takenUtc?.hasSuffix("Z") == true)
    #expect(description.favourite == true)
    #expect(description.albums == ["Trips"])
    #expect(description.latitude == 48.85)
    #expect(description.caption == nil)
  }
}
