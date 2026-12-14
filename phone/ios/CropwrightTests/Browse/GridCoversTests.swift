import Foundation
import OPPhoneCore
import Testing

@testable import Cropwright

/// Answers the cover read from a script and remembers each call.
private final class ScriptedCovers: CoverSource, @unchecked Sendable {
  private let lock = NSLock()
  private var _calls: [[String]] = []
  private var _pending = false
  let face = CoverBox(kind: .face, style: .blur, x1: 0.1, y1: 0.1, x2: 0.3, y2: 0.3)

  var calls: [[String]] { lock.withLock { _calls } }
  var pending: Bool {
    get { lock.withLock { _pending } }
    set { lock.withLock { _pending = newValue } }
  }

  func covers(imageIds: [String], cancel: CancelToken) async -> [CellCover] {
    lock.withLock { _calls.append(imageIds) }
    let pending = self.pending
    return imageIds.map {
      CellCover(imageId: $0, redact: pending ? [] : [face], redactPending: pending)
    }
  }
}

@MainActor
@Suite struct GridCoversTests {
  private func covers(_ source: CoverSource) -> GridCovers {
    GridCovers(source: source, window: .milliseconds(1), retryAfter: .milliseconds(1))
  }

  /// Waits, at most two seconds, until `done` holds; the grid asks on a task of its own.
  private func eventually(_ done: @MainActor () -> Bool) async -> Bool {
    for _ in 0..<400 {
      if done() { return true }
      try? await Task.sleep(for: .milliseconds(5))
    }
    return done()
  }

  @Test func aCellWithNoAnswerYetIsCoveredWhole() {
    let grid = covers(ScriptedCovers())
    grid.show("a")
    #expect(grid.coverOf("a") == .unknown)
    #expect(grid.coverOf("a").coversWhole)
  }

  @Test func cellsThatAppearTogetherAreAskedInOneCallAndDrawTheServedBoxes() async {
    let source = ScriptedCovers()
    let grid = covers(source)
    ["a", "b", "c"].forEach(grid.show)
    #expect(await eventually { !grid.coverOf("c").coversWhole })
    #expect(source.calls == [["a", "b", "c"]])
    #expect(grid.coverOf("b") == .served(boxes: [source.face], pending: false))
  }

  @Test func aCellThatLeftTheScreenIsNotAsked() async {
    let source = ScriptedCovers()
    let grid = covers(source)
    grid.show("a")
    grid.show("b")
    grid.hide("a")
    #expect(await eventually { !grid.coverOf("b").coversWhole })
    #expect(source.calls == [["b"]])
  }

  @Test func aStoreChangeAsksEveryCellOnScreenAgain() async {
    let source = ScriptedCovers()
    let grid = covers(source)
    grid.show("a")
    #expect(await eventually { source.calls.count == 1 })
    grid.storeChanged()
    #expect(await eventually { source.calls.count == 2 })
    #expect(source.calls == [["a"], ["a"]])
  }

  @Test func aPendingAnswerIsAskedAgainAndTheSettledOneIsNot() async throws {
    let source = ScriptedCovers()
    source.pending = true
    let grid = covers(source)
    grid.show("a")
    #expect(await eventually { source.calls.count >= 1 })
    #expect(grid.coverOf("a").coversWhole)
    source.pending = false
    #expect(await eventually { !grid.coverOf("a").coversWhole })
    let settledAt = source.calls.count
    try await Task.sleep(for: .milliseconds(100))  // settle: a settled answer is not asked again
    #expect(source.calls.count == settledAt)
  }

  @Test func aCoreThatLeavesAnIdOutCoversItWhole() async {
    let silent = Silent()
    let grid = GridCovers(source: silent, window: .milliseconds(1), retryAfter: .seconds(60))
    grid.show("a")
    #expect(await eventually { silent.asked })
    #expect(grid.coverOf("a").coversWhole)
  }
}

private final class Silent: CoverSource, @unchecked Sendable {
  private let lock = NSLock()
  private var _asked = false
  var asked: Bool { lock.withLock { _asked } }

  func covers(imageIds: [String], cancel: CancelToken) async -> [CellCover] {
    lock.withLock { _asked = true }
    return []
  }
}
