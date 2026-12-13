import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// The server answers an upload once it kept the file and analyses it later, so a description (favourite, albums)
/// is sent only once the core proved the original; until then the asset stays queued for the next pass.
@MainActor
@Suite struct DescribeAfterVerifyTests {
  private func acceptedRig() async throws -> (BackupRig, ResourceKey) {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.now)
    let key = try #require(rig.uploader.keys.first)
    try rig.acceptNamed(key, imageId: "img-1")
    rig.describeQueue.add(key.localRef)
    return (rig, key)
  }

  @Test func anAssetWhoseOriginalIsNotProvedYetStaysQueuedForTheNextPass() async throws {
    let (rig, key) = try await acceptedRig()
    try await rig.controller.describe(CancelToken())
    #expect(rig.describeQueue.pending() == [key.localRef], "uploaded, not verified: not described, not dropped")
  }

  @Test func aPassVerifiesBeforeItDescribesSoTheFreshUploadIsDescribedInTheSamePass() async throws {
    let (rig, key) = try await acceptedRig()
    await rig.controller.run(.appOpen)
    #expect(rig.controller.phase == .finished)
    #expect(rig.describeQueue.pending().isEmpty, "\(key.localRef) was proved, then described")
  }

  @Test func anAssetTheLibraryNoLongerHasIsDroppedNotKeptForever() async throws {
    let (rig, key) = try await acceptedRig()
    rig.library.remove("A/L0/001")
    try await rig.controller.describe(CancelToken())
    #expect(!rig.describeQueue.pending().contains(key.localRef))
  }
}
