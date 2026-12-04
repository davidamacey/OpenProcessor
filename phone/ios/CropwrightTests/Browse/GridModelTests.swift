import Foundation
import OPPhoneCore
import Testing

@testable import Cropwright

/// The sections a grid shows, read from a store fixture. Each test fails on a tree without `Browse/`: the
/// types it names do not exist there.
@MainActor
@Suite struct GridModelTests {
  private let english = Locale(identifier: "en_US")

  private func timeline(_ reader: FakeReader) -> GridModel {
    GridModel(source: TimelineSource(reader: reader, locale: english))
  }

  @Test func sectionsAreMonthsNewestFirstWithTheUndatedLast() {
    let reader = FakeReader([
      samplePhoto("a", taken: "2019-06-14T18:22:05"),
      samplePhoto("b", taken: "2026-03-10T09:00:00"),
      samplePhoto("c", taken: "2026-03-11T09:00:00"),
      samplePhoto("d", taken: nil),
    ])
    let model = timeline(reader)
    model.reload()
    #expect(model.sections.map(\.id) == ["2026-03", "2019-06", ""])
    #expect(model.sections.map(\.title) == ["March 2026", "June 2019", "Undated"])
    #expect(model.sections[0].ids == ["c", "b"])
    #expect(model.orderedIds == ["c", "b", "a", "d"])
    #expect(model.phase == .read)
  }

  @Test func theFirstReadStopsAfterAboutAScreenfulAndLoadMoreContinues() {
    var photos: [Photo] = []
    for month in 1...5 {
      for number in 0..<400 {
        photos.append(samplePhoto(String(format: "m%d-%03d", month, number), taken: "2026-0\(month)-10T09:00:00"))
      }
    }
    let model = timeline(FakeReader(photos))
    model.reload()
    #expect(model.sections.count == 2)
    #expect(model.photos.count == 800)
    model.loadMore()
    #expect(model.sections.count == 4)
    model.loadMore()
    #expect(model.sections.count == 5)
    model.loadMore()
    #expect(model.sections.count == 5)
  }

  @Test func aPhotoThatMovedMonthBetweenReadsAppearsOnce() {
    let reader = FakeReader([samplePhoto("a", taken: "2026-03-10T09:00:00")])
    let both = DuplicatingSource(inner: TimelineSource(reader: reader, locale: english))
    let model = GridModel(source: both)
    model.reload()
    #expect(model.orderedIds == ["a"])
  }

  @Test func aChangedPhotoIsMarkedSoItsTileIsRedrawn() {
    let reader = FakeReader([samplePhoto("a"), samplePhoto("b", taken: "2026-03-09T09:00:00")])
    let model = timeline(reader)
    model.reload()
    #expect(model.changed.isEmpty)
    reader.replace(samplePhoto("a", favourite: true))
    model.reload()
    #expect(model.changed == ["a"])
  }

  @Test func anEmptyLibraryHasNoSectionsAndIsRead() {
    let model = timeline(FakeReader([]))
    model.reload()
    #expect(model.isEmpty)
    #expect(model.phase == .read)
  }

  @Test func aFailedReadSaysSoWithASentence() {
    let reader = FakeReader([samplePhoto("a")])
    reader.failing = true
    let model = timeline(reader)
    model.reload()
    guard case .failed(let sentence) = model.phase else {
      Issue.record("the failed read was not reported")
      return
    }
    #expect(!sentence.isEmpty)
  }

  @Test func anAlbumKeepsTheOrderTheStoreServed() {
    let reader = FakeReader([samplePhoto("a"), samplePhoto("b"), samplePhoto("c")])
    let album = Album(albumId: "album", name: "Trip", coverImageId: nil, count: 3, sort: "position", updated: "")
    reader.add(album: album, members: ["c", "a", "b"])
    let model = GridModel(source: AlbumSource(reader: reader, albumId: "album"))
    model.reload()
    #expect(model.orderedIds == ["c", "a", "b"])
  }

  @Test func theFavouritesAreTheMarkedPhotosOnly() {
    let reader = FakeReader([samplePhoto("a", favourite: true), samplePhoto("b")])
    let model = GridModel(source: FavouritesSource(reader: reader))
    model.reload()
    #expect(model.orderedIds == ["a"])
  }
}

/// A source whose second section repeats the first one's photos, as two reads of a moving store could.
private struct DuplicatingSource: GridSource {
  let inner: TimelineSource

  func sections() throws -> [SectionInfo] {
    try inner.sections() + [SectionInfo(id: "again", title: nil)]
  }

  func page(section: String, after: String?, limit: UInt32) throws -> PhotoPage {
    try inner.page(section: section == "again" ? "2026-03" : section, after: after, limit: limit)
  }
}

@Suite struct PrefetchWindowTests {
  @Test func theWindowIsTheVisibleTilesAndOneScreenOnEachSide() {
    #expect(PrefetchWindow.range(visible: 40...49, total: 200) == 30..<60)
  }

  @Test func theWindowStopsAtTheEdgesOfTheList() {
    #expect(PrefetchWindow.range(visible: 0...9, total: 200) == 0..<20)
    #expect(PrefetchWindow.range(visible: 190...199, total: 200) == 180..<200)
  }

  @Test func aShortListIsWhollyInTheWindow() {
    #expect(PrefetchWindow.range(visible: 0...2, total: 3) == 0..<3)
  }
}

@Suite struct BrowseTextTests {
  @Test func aMonthIsNamedInTheLocale() {
    #expect(MonthTitle.text(for: "2019-06", locale: Locale(identifier: "en_US")) == "June 2019")
    #expect(MonthTitle.text(for: "2019-06", locale: Locale(identifier: "de_DE")) == "Juni 2019")
  }

  @Test func theUndatedSectionHasAName() {
    #expect(MonthTitle.text(for: "") == String(localized: "Undated"))
  }

  @Test func theServersWallClockTimeIsShownUnshifted() {
    let text = LocalTime.text("2019-06-14T18:22:05", locale: Locale(identifier: "en_US"))
    #expect(text?.contains("June 14, 2019") == true)
    #expect(text?.contains("6:22") == true)
  }

  @Test func aTimeThatIsNotTheServersShapeIsShownAsItIs() {
    #expect(LocalTime.text("last summer") == "last summer")
    #expect(LocalTime.text(nil) == nil)
  }
}
