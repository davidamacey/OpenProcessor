import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// Export and plan: each new resource is written to a file once, the core hashes it and checks it
/// with the library, and the core's plan keeps an asset's resources together.
@MainActor
@Suite struct ResourceExporterTests {
  private func plans(_ rig: BackupRig, of identifier: String) throws -> [UploadPlan] {
    try rig.queued().filter { $0.localRef == LibraryScanner.localRef(of: identifier) }
  }

  @Test func aLivePhotoYieldsAnOriginalAndAMotionMember() async throws {
    let rig = try BackupRig([.live("L/L0/001")])
    await rig.runWithoutUploading()
    #expect(rig.controller.phase == .finished)
    var plans = try plans(rig, of: "L/L0/001")
    #expect(plans.map(\.role) == [.original], "the clip waits for the server to accept its still")
    let original = try #require(plans.first)
    try rig.accept(ResourceKey(localRef: original.localRef, kind: original.kind))
    plans = try self.plans(rig, of: "L/L0/001")
    #expect(plans.map(\.role) == [.motion])
    #expect(plans.first?.ofImageId == original.imageId)
  }

  @Test func anEditedPhotoYieldsAnOriginalAnEditedAndARecipeMember() async throws {
    let rig = try BackupRig([.edited("E/L0/001")])
    await rig.runWithoutUploading()
    var plans = try plans(rig, of: "E/L0/001")
    #expect(plans.map(\.role) == [.original], "the edit waits for the server to accept the original")
    let original = try #require(plans.first)
    try rig.accept(ResourceKey(localRef: original.localRef, kind: original.kind))
    plans = try self.plans(rig, of: "E/L0/001")
    #expect(Set(plans.map(\.role)) == [.edited, .recipe])
    #expect(Set(plans.map(\.kind)) == [.fullSizePhoto, .adjustmentData])
  }

  @Test func aResourceTheCoreKnowsIsNeverReadAgain() async throws {
    let rig = try BackupRig([.edited("E/L0/001")])
    await rig.controller.run(.appOpen)
    #expect(rig.writer.writes.count == 3)
    rig.library.expireHistory()
    await rig.controller.run(.appOpen)
    #expect(rig.library.scopeReads == 2)
    #expect(rig.writer.writes.count == 3)
  }

  @Test func anICloudOriginalWaitsWhileTheSwitchIsOff() async throws {
    let rig = try BackupRig([.still("C/L0/001")])
    rig.defaults.set(false, forKey: DeviceSettings.Key.icloudOriginals)
    rig.writer.onlyInICloud("C/L0/001")
    await rig.controller.run(.appOpen)
    #expect(rig.controller.phase == .finished)
    #expect(try rig.queued().isEmpty)
    let failures = try rig.backup.failures(after: nil, limit: 10).items
    #expect(failures.map(\.code) == [ExportFailure.needsNetwork.code])
    #expect(failures.first?.stage == .export)
    #expect(failures.first?.sentence == ExportFailure.needsNetwork.sentence)
    #expect(rig.controller.status?.failed == 1)
  }

  @Test func lowDataModeKeepsAnICloudOriginalInICloud() async throws {
    let rig = try BackupRig([.still("C/L0/001")])
    rig.writer.onlyInICloud("C/L0/001")
    rig.path.set(PathSnapshot(satisfied: true, constrained: true, expensive: false))
    await rig.controller.run(.appOpen)
    #expect(try rig.queued().isEmpty)
    #expect(try rig.backup.failures(after: nil, limit: 10).items.count == 1)
  }

  @Test func aFailedExportIsNotHandedOutAgainInThePass() async throws {
    let rig = try BackupRig([.still("C/L0/001"), .still("D/L0/001")])
    rig.defaults.set(false, forKey: DeviceSettings.Key.icloudOriginals)
    rig.writer.onlyInICloud("C/L0/001")
    await rig.controller.run(.appOpen)
    #expect(rig.writer.writes.map(\.localRef) == [LibraryScanner.localRef(of: "D/L0/001")])
    #expect(try rig.toExport().isEmpty)
  }
}

/// A PhotoKit data request written to a file: cancelling the task cancels the request.
@MainActor
@Suite struct DataRequestFileTests {
  private let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)

  @Test func theChunksAreWrittenInTheOrderTheyCome() async throws {
    defer { try? FileManager.default.removeItem(at: file) }
    try await DataRequestFile.write(
      to: file,
      start: { receive, done in
        receive(Data("ab".utf8))
        receive(Data("cd".utf8))
        done(nil)
        return 1
      }, cancel: { _ in })
    #expect(try Data(contentsOf: file) == Data("abcd".utf8))
  }

  @Test func theErrorOfTheRequestIsThrown() async {
    defer { try? FileManager.default.removeItem(at: file) }
    await #expect(throws: ExportFailure.needsNetwork) {
      try await DataRequestFile.write(
        to: file,
        start: { _, done in
          done(ExportFailure.needsNetwork)
          return 1
        }, cancel: { _ in })
    }
  }

  @Test func cancellingTheTaskCancelsTheRequest() async {
    defer { try? FileManager.default.removeItem(at: file) }
    let started = Flag()
    let cancelled = Tally()
    var failure: (any Error)?
    let read = Task {
      do {
        try await DataRequestFile.write(
          to: file,
          start: { _, _ in
            started.set(true)
            return 7
          }, cancel: { if $0 == 7 { cancelled.add() } })
      } catch {
        failure = error
      }
    }
    #expect(await eventually { started.isOn })
    read.cancel()
    #expect(await eventually { failure != nil }, "the read ends although the request never answers")
    #expect(failure is CancellationError)
    #expect(cancelled.count == 1)
  }
}
