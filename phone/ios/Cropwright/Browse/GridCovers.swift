import Foundation
import OPPhoneCore
import Observation

/// Where the cover read goes: the core's `Browse`, or a stand-in in a test.
protocol CoverSource: Sendable {
  func covers(imageIds: [String], cancel: CancelToken) async -> [CellCover]
}

extension Browse: CoverSource {}

/// What to draw over the thumbnails the grids show. The sync feed carries no boxes, so the cells on screen are asked
/// for as a batch (one call for all that appeared in the same moment); the core keeps what it was told and asks the
/// server again when the photo's row changes or the answer is old. A cell with no answer, an answer the call could
/// not get, and a photo the server has not finished analysing are all covered whole: the picture is replaced by a
/// placeholder until a later answer says what to draw. Cells still covered whole are asked again after a few seconds,
/// and every cell on screen is asked again when the store changes (the core answers the ones it kept without a call).
/// It draws what is served and decides nothing.
@MainActor
@Observable
final class GridCovers {
  /// The last answer of each photo asked about. Read it through `coverOf`.
  private(set) var covers: [String: PictureCover] = [:]
  /// Goes up with every answer, so a screen that shows tiles reads them again.
  private(set) var revision = 0

  @ObservationIgnored private let source: CoverSource
  @ObservationIgnored private let window: Duration
  @ObservationIgnored private let retryAfter: Duration
  @ObservationIgnored private let cancel = CancelToken()
  @ObservationIgnored private var shown: [String: Int] = [:]
  @ObservationIgnored private var round: Task<Void, Never>?
  @ObservationIgnored private var retry: Task<Void, Never>?
  @ObservationIgnored private var again = false
  @ObservationIgnored private var everything = false

  init(
    source: CoverSource, window: Duration = .milliseconds(50), retryAfter: Duration = .seconds(4)
  ) {
    self.source = source
    self.window = window
    self.retryAfter = retryAfter
  }

  /// The cover of a photo: `.unknown`, which covers it whole, until an answer came.
  func coverOf(_ imageId: String) -> PictureCover { covers[imageId] ?? .unknown }

  /// A cell for `imageId` is on screen.
  func show(_ imageId: String) {
    shown[imageId, default: 0] += 1
    ask(everything: false)
  }

  /// A cell for `imageId` left the screen.
  func hide(_ imageId: String) {
    guard let count = shown[imageId] else { return }
    if count > 1 { shown[imageId] = count - 1 } else { shown[imageId] = nil }
  }

  /// The store changed: every cell on screen is asked about again.
  func storeChanged() { ask(everything: true) }

  private func ask(everything: Bool) {
    self.everything = self.everything || everything
    if round != nil {
      again = true
      return
    }
    round = Task { [weak self] in await self?.run() }
  }

  private func run() async {
    repeat {
      again = false
      try? await Task.sleep(for: window)
      let refresh = everything
      everything = false
      let wanted = shown.keys.filter { refresh || coverOf($0).coversWhole }.sorted()
      if !wanted.isEmpty { await read(wanted) }
    } while again
    round = nil
    retryWhatIsStillCovered()
  }

  private func read(_ imageIds: [String]) async {
    let answers = await source.covers(imageIds: imageIds, cancel: cancel)
    for answer in answers {
      covers[answer.imageId] = .served(boxes: answer.redact, pending: answer.redactPending)
    }
    revision += 1
  }

  private func retryWhatIsStillCovered() {
    retry?.cancel()
    guard shown.keys.contains(where: { coverOf($0).coversWhole }) else { return }
    retry = Task { [weak self, retryAfter] in
      try? await Task.sleep(for: retryAfter)
      guard !Task.isCancelled else { return }
      self?.ask(everything: false)
    }
  }
}
