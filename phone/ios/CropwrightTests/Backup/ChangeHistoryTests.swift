import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// The change history: a pass reads only what changed since the saved token; no token or an expired
/// one starts a full scan; deletions on the phone reach the core.
@MainActor
@Suite struct ChangeHistoryTests {
  private func refs(_ resources: [LocalResource]) -> Set<String> { Set(resources.map(\.localRef)) }

  @Test func withoutATokenTheFirstReadIsAFullScan() throws {
    let rig = try BackupRig([.still("A/L0/001")])
    #expect(rig.history.read() == .fullScan(token: try rig.library.currentToken()))
  }

  @Test func anExpiredTokenTriggersAFullScan() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    rig.library.add(.still("B/L0/001"))
    rig.library.expireHistory()
    #expect(rig.history.read() == .fullScan(token: try rig.library.currentToken()))

    await rig.controller.run(.appOpen)
    #expect(rig.controller.phase == .finished)
    #expect(rig.library.scopeReads == 2)
    #expect(refs(try rig.toExport()).contains(LibraryScanner.localRef(of: "B/L0/001")))
    // The token of the full scan is saved: the next pass reads changes again.
    if case .fullScan = rig.history.read() { Issue.record("the full scan's token was not saved") }
  }

  @Test func aPassAfterTheFirstReadsOnlyTheChanges() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.controller.run(.appOpen)
    rig.library.add(.live("B/L0/001"))
    await rig.controller.run(.appOpen)
    #expect(rig.library.scopeReads == 1)
    let both: Set = [LibraryScanner.localRef(of: "A/L0/001"), LibraryScanner.localRef(of: "B/L0/001")]
    #expect(refs(try rig.toExport()) == both)
  }

  @Test func aDeletionOnThePhoneReachesTheCore() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    await rig.controller.run(.appOpen)
    rig.library.remove("A/L0/001")
    await rig.controller.run(.appOpen)
    #expect(refs(try rig.toExport()) == [LibraryScanner.localRef(of: "B/L0/001")])
  }

  @Test func underLimitedAccessAnUnseenAssetIsNotADeletion() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")], access: .limited)
    await rig.controller.run(.appOpen)
    rig.library.remove("A/L0/001")
    await rig.controller.run(.appOpen)
    #expect(refs(try rig.toExport()).count == 2)
  }

  @Test func aFullScanFindsDeletionsTheHistoryLost() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    await rig.controller.run(.appOpen)
    rig.library.remove("A/L0/001", logged: false)
    rig.library.expireHistory()
    await rig.controller.run(.appOpen)
    #expect(refs(try rig.toExport()) == [LibraryScanner.localRef(of: "B/L0/001")])
  }
}
