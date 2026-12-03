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
    await rig.controller.run(.appOpen)
    #expect(rig.controller.phase == .finished)
    let plans = try plans(rig, of: "L/L0/001")
    #expect(Set(plans.map(\.role)) == [.original, .motion])
    let original = plans.first { $0.role == .original }
    #expect(plans.first { $0.role == .motion }?.ofImageId == original?.imageId)
  }

  @Test func anEditedPhotoYieldsAnOriginalAnEditedAndARecipeMember() async throws {
    let rig = try BackupRig([.edited("E/L0/001")])
    await rig.controller.run(.appOpen)
    let plans = try plans(rig, of: "E/L0/001")
    #expect(Set(plans.map(\.role)) == [.original, .edited, .recipe])
    #expect(Set(plans.map(\.kind)) == [.photo, .fullSizePhoto, .adjustmentData])
    #expect(plans.allSatisfy { rig.exporter.holds(ResourceKey(localRef: $0.localRef, kind: $0.kind)) })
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
