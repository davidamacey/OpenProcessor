import Foundation
@preconcurrency import OPPhoneCore
import Testing

@testable import Cropwright

/// The stats and lists of the Backup tab, read from the core's local queue (no server in reach): what is
/// left and how big it is, the files behind the count, and the words that say it.
@MainActor
@Suite struct BackupListsTests {
  @Test func theTotalsOfWhatIsLeftComeFromTheLocalQueueWhileOffline() async throws {
    let rig = try BackupRig([.still("A/L0/001"), .live("B/L0/001")])
    await rig.runWithoutUploading()
    rig.controller.refreshStatus()
    let left = try #require(rig.controller.left)
    #expect(left.count == 3, "a still, a Live Photo's still and its clip")
    #expect(left.count == rig.controller.status?.waiting)
  }

  @Test func theFilesLeftAreAPagedListOfTheQueue() async throws {
    let rig = try BackupRig((0..<7).map { .still("C/L0/\($0)") })
    await rig.runWithoutUploading()
    var seen: [String] = []
    var after: String?
    for _ in 0..<10 {
      let page = try #require(rig.controller.leftPage(after: after, limit: 3))
      #expect(page.items.count <= 3)
      seen += page.items.map(\.localRef)
      guard let next = page.next else { break }
      after = next
    }
    #expect(seen.count == 7)
    #expect(Set(seen).count == 7, "no repeats")
  }

  @Test func theWordsSayHowManyAndHowBigAndWhenTheSizeIsNotKnownYet() {
    let sized = BackupWords.left(count: 1240, bytes: 18_400_000_000, unsized: 0)
    #expect(sized.contains("1,240 photos and videos"))
    #expect(sized.contains("18.4 GB"))
    #expect(sized.hasSuffix("left to back up"))
    let partly = BackupWords.left(count: 1240, bytes: 18_400_000_000, unsized: 12)
    #expect(partly.contains("at least 18.4 GB"))
    let unknown = BackupWords.left(count: 40, bytes: 0, unsized: 40)
    #expect(unknown == "40 photos and videos left to back up")
    #expect(BackupWords.left(count: 0, bytes: 0, unsized: 0) == "Everything is backed up")
  }
}
