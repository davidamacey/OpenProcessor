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
    #expect(left.count == 2, "a photo and a Live Photo, whose still and clip are one")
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

  @Test func aFailedPassKeepsTheListAndCountsThatCannotBeReadAreNoSpinnerForEver() {
    let held = BackupStatus(backedUp: 2, onServer: 0, waiting: 1, failed: 0)
    let none = BackupStatus(backedUp: 0, onServer: 0, waiting: 0, failed: 0)
    func content(_ phase: BackupController.Phase, _ status: BackupStatus?, read: Bool = true) -> BackupContent {
      BackupContent.of(canRead: true, phase: phase, status: status, statusRead: read)
    }
    #expect(content(.failed("No."), held) == .list(failure: "No."))
    #expect(content(.failed("No."), none) == .list(failure: "No."), "zero counts are held counts")
    #expect(content(.failed("No."), nil) == .unavailable("No."))
    #expect(content(.idle, nil) == .unavailable(nil), "read and not held: not a spinner")
    #expect(content(.idle, nil, read: false) == .loading)
    #expect(content(.running, nil) == .loading)
    #expect(content(.running, none) == .loading)
    #expect(content(.finished, none) == .empty)
    let refused = BackupContent.of(canRead: true, phase: .finished, status: none, statusRead: true, refused: true)
    #expect(refused == .list(failure: nil), "the list carries the status card and its Connect again")
    #expect(content(.finished, held) == .list(failure: nil))
  }

  @Test func aPausedBackupWithNothingListedShowsTheListWithResume() {
    let none = BackupStatus(backedUp: 0, onServer: 0, waiting: 0, failed: 0)
    let paused = BackupContent.of(canRead: true, phase: .idle, status: none, statusRead: true, paused: true)
    #expect(paused == .list(failure: nil), "the list carries Paused and Resume backup; the empty page has neither")
    let left = WaitingTotals(count: 0, bytes: 0, unsizedCount: 0)
    #expect(BackupWords.left(left, of: none) == nil, "photos that were not listed are not called backed up")
    let held = BackupStatus(backedUp: 2, onServer: 0, waiting: 0, failed: 0)
    #expect(BackupWords.left(left, of: held) == "Everything is backed up")
    #expect(BackupWords.emptyQueue(of: none) == "Nothing to back up yet", "the list behind Waiting")
    #expect(BackupWords.emptyQueue(of: held) == "Everything is backed up")
  }

  @Test func anEmptyQueueIsNotCalledBackedUpWhileTheServerIsStillProcessing() {
    let left = WaitingTotals(count: 0, bytes: 0, unsizedCount: 0)
    let held = BackupStatus(backedUp: 2, onServer: 3, waiting: 0, failed: 0)
    let words = "Everything is sent. The server is still processing."
    #expect(BackupWords.left(left, of: held) == words)
    #expect(BackupWords.emptyQueue(of: held) == words)
  }

  @Test func aFailedFileSaysWhenItIsTriedAgainOnlyWhileThatIsAhead() {
    let now = Date(timeIntervalSince1970: 1_000_000)
    func next(_ retryAt: Int64) -> String? {
      let failure = BackupFailure(
        localRef: "a", kind: .photo, stage: .upload, code: "server", sentence: nil, attempts: 1, retryAt: retryAt)
      return FailureWords.nextTry(of: failure, now: now)
    }
    #expect(next(1_000_060)?.hasPrefix("Tries again at ") == true)
    #expect(next(1_000_000) == nil)
    #expect(next(0) == nil)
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
  }
}
