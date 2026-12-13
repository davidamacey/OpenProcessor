import Testing

@testable import Cropwright

/// What the Backup tab says a pass is doing: "Backing up N of M" from the uploads handed to the system's session,
/// whether or not the pass that handed them over is still running.
@Suite struct BackupActivityTests {
  @Test func transfersCountWhatWasHandedOverAndWhatEnded() {
    var transfers = Transfers()
    for _ in 0..<3 { transfers.hand() }
    #expect((transfers.handed, transfers.ended, transfers.pending) == (3, 0, 3))
    transfers.end(.accepted)
    transfers.end(.failed)
    #expect((transfers.ended, transfers.failed, transfers.pending) == (2, 1, 1))
    transfers.end(.cancelled)
    #expect((transfers.handed, transfers.pending) == (2, 0), "a cancelled upload goes back to the queue")
  }

  @Test func uploadsOfAnEarlierLaunchAreAdoptedNotLost() {
    var transfers = Transfers()
    transfers.adopt(held: 4)
    #expect(transfers.pending == 4)
    transfers.adopt(held: 2)
    #expect(transfers.pending == 4, "never fewer than are known")
  }

  @Test func aTransferInFlightIsBackingUpWhateverTheStage() {
    var transfers = Transfers()
    for _ in 0..<28 { transfers.hand() }
    for _ in 0..<5 { transfers.end(.accepted) }
    #expect(BackupActivity.of(stage: .idle, transfers: transfers) == .sending(done: 5, total: 28))
    #expect(BackupActivity.of(stage: .sending, transfers: transfers) == .sending(done: 5, total: 28))
    #expect(BackupActivity.sending(done: 5, total: 28).words == "Backing up 5 of 28")
  }

  @Test func theStageSaysWhatHappensBeforeAndAfterTheTransfers() {
    let none = Transfers()
    #expect(BackupActivity.of(stage: .idle, transfers: none) == nil)
    #expect(BackupActivity.of(stage: .preparing, transfers: none) == .preparing)
    #expect(BackupActivity.of(stage: .sending, transfers: none) == .processing)
    #expect(BackupActivity.of(stage: .processing, transfers: none) == .processing)
    #expect(BackupActivity.preparing.words == "Preparing to back up")
    #expect(BackupActivity.processing.words == "Processing on the server")
  }

  @Test func theBarFillsWithTheEndedShare() {
    #expect(BackupActivity.sending(done: 5, total: 20).fraction == 0.25)
    #expect(BackupActivity.preparing.fraction == nil)
  }
}
