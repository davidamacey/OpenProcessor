import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// The change history: a pass reads only what changed since the saved token; no token or an expired
/// one starts a full scan; deletions on the phone reach the core.
@MainActor
@Suite struct ChangeHistoryTests {
  private func refs(_ resources: Set<ResourceKey>) -> Set<String> { Set(resources.map(\.localRef)) }

  @Test func withoutATokenTheFirstReadIsAFullScan() throws {
    let rig = try BackupRig([.still("A/L0/001")])
    #expect(rig.history.read() == .fullScan(token: try rig.library.currentToken()))
  }

  @Test func anExpiredTokenTriggersAFullScan() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.runWithoutUploading()
    rig.library.add(.still("B/L0/001"))
    rig.library.expireHistory()
    #expect(rig.history.read() == .fullScan(token: try rig.library.currentToken()))

    await rig.runWithoutUploading()
    #expect(rig.controller.phase == .finished)
    #expect(rig.library.scopeReads == 2)
    #expect(refs(try rig.listed()).contains(LibraryScanner.localRef(of: "B/L0/001")))
    // The token of the full scan is saved: the next pass reads changes again.
    if case .fullScan = rig.history.read() { Issue.record("the full scan's token was not saved") }
  }

  @Test func aPassAfterTheFirstReadsOnlyTheChanges() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.runWithoutUploading()
    rig.library.add(.live("B/L0/001"))
    await rig.runWithoutUploading()
    #expect(rig.library.scopeReads == 1)
    let both: Set = [LibraryScanner.localRef(of: "A/L0/001"), LibraryScanner.localRef(of: "B/L0/001")]
    #expect(refs(try rig.listed()) == both)
  }

  @Test func aDeletionOnThePhoneReachesTheCore() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    await rig.runWithoutUploading()
    rig.library.remove("A/L0/001")
    await rig.runWithoutUploading()
    #expect(refs(try rig.listed()) == [LibraryScanner.localRef(of: "B/L0/001")])
  }

  @Test func underLimitedAccessAnUnseenAssetIsNotADeletion() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")], access: .limited)
    await rig.runWithoutUploading()
    rig.library.remove("A/L0/001")
    await rig.runWithoutUploading()
    #expect(refs(try rig.listed()).count == 2)
  }

  @Test func aFullScanFindsDeletionsTheHistoryLost() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .still("B/L0/001")])
    await rig.runWithoutUploading()
    rig.library.remove("A/L0/001", logged: false)
    rig.library.expireHistory()
    await rig.runWithoutUploading()
    #expect(refs(try rig.listed()) == [LibraryScanner.localRef(of: "B/L0/001")])
  }

  /// 0.7.0 saved the bare token and did not list hidden photos and unpicked burst frames; the history says nothing of
  /// them, because they were always there.
  @Test func afterAnUpgradeTheWholeLibraryIsListedOnceSoWhatTheOldRulesLeftOutIsBackedUp() async throws {
    let rig = try BackupRig([.still("A/L0/001")])
    await rig.runWithoutUploading()
    try rig.library.currentToken().write(to: rig.history.file)
    rig.library.addUnlogged(.still("hidden/L0/001"))

    await rig.runWithoutUploading()

    #expect(refs(try rig.listed()).contains(LibraryScanner.localRef(of: "hidden/L0/001")))
    #expect(rig.library.scopeReads == 2)
    await rig.runWithoutUploading()
    #expect(rig.library.scopeReads == 2, "once: the next pass reads only the changes")
  }
}
