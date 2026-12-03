import Foundation
import Observation
import OPPhoneCore

/// One block of tiles under one heading: a month of the timeline, or the whole of a favourites or album list.
struct SectionInfo: Sendable, Equatable {
  let id: String
  let title: String?
}

struct GridSection: Equatable, Identifiable {
  let id: String
  let title: String?
  let ids: [String]
}

/// A list of photos in sections, read a page at a time from the core's copy of the library.
protocol GridSource: Sendable {
  func sections() throws -> [SectionInfo]
  func page(section: String, after: String?, limit: UInt32) throws -> PhotoPage
}

/// The timeline: one section per month, newest first, the undated last.
struct TimelineSource: GridSource {
  let reader: LibraryReading
  var locale: Locale = .current

  func sections() throws -> [SectionInfo] {
    try reader.months().map { SectionInfo(id: $0.month, title: MonthTitle.text(for: $0.month, locale: locale)) }
  }

  func page(section: String, after: String?, limit: UInt32) throws -> PhotoPage {
    try reader.timelinePage(month: section, after: after, limit: limit)
  }
}

/// The favourites: one section, newest first.
struct FavouritesSource: GridSource {
  let reader: LibraryReading

  func sections() throws -> [SectionInfo] { [SectionInfo(id: "favourites", title: nil)] }

  func page(section: String, after: String?, limit: UInt32) throws -> PhotoPage {
    try reader.favouritesPage(after: after, limit: limit)
  }
}

/// An album's photos in the order the server served.
struct AlbumSource: GridSource {
  let reader: LibraryReading
  let albumId: String

  func sections() throws -> [SectionInfo] { [SectionInfo(id: albumId, title: nil)] }

  func page(section: String, after: String?, limit: UInt32) throws -> PhotoPage {
    try reader.albumPage(albumId: albumId, after: after, limit: limit)
  }
}

enum MonthTitle {
  /// "June 2019" for `2019-06`; the undated photos' section is called "Undated".
  static func text(for month: String, locale: Locale = .current) -> String {
    let parts = month.split(separator: "-").compactMap { Int($0) }
    guard parts.count == 2 else { return String(localized: "Undated") }
    var calendar = Calendar(identifier: .gregorian)
    calendar.timeZone = TimeZone(identifier: "UTC") ?? .current
    guard let date = calendar.date(from: DateComponents(year: parts[0], month: parts[1], day: 1)) else {
      return month
    }
    let formatter = DateFormatter()
    formatter.calendar = calendar
    formatter.timeZone = calendar.timeZone
    formatter.locale = locale
    formatter.setLocalizedDateFormatFromTemplate("yMMMM")
    return formatter.string(from: date)
  }
}

/// The tiles a grid has to prefetch: those on screen and as many again on each side (one screen).
enum PrefetchWindow {
  static func range(visible: ClosedRange<Int>, total: Int) -> Range<Int> {
    let screen = visible.count
    let lower = max(0, visible.lowerBound - screen)
    let upper = min(total, visible.upperBound + 1 + screen)
    return lower..<max(lower, upper)
  }
}

/// What a grid shows: the sections read so far and the photos in them. A timeline of ten thousand photos
/// is read month by month as the person scrolls toward the end.
@MainActor
@Observable
final class GridModel {
  enum Phase: Equatable {
    case notRead
    case read
    case failed(String)
  }

  static let firstLoad = 600
  static let pageSize: UInt32 = 500

  /// What has been read: the sections, their photos, and how many of the source's sections that took.
  private struct Loaded {
    var sections: [GridSection] = []
    var photos: [String: Photo] = [:]
    var infoCount = 0
  }

  private(set) var phase: Phase = .notRead
  private(set) var sections: [GridSection] = []
  private(set) var photos: [String: Photo] = [:]
  /// The photos whose row changed in the last read, so their tiles are redrawn.
  private(set) var changed: Set<String> = []
  private let source: GridSource
  private var infos: [SectionInfo] = []
  private var infoCount = 0

  init(source: GridSource) { self.source = source }

  var isEmpty: Bool { sections.isEmpty }

  /// Every photo of the loaded sections, in the order the grid shows them.
  var orderedIds: [String] { sections.flatMap(\.ids) }

  /// Read again: the sections already shown, and more up to the first screenfuls when there were fewer.
  func reload() {
    do {
      infos = try source.sections()
      var loaded = Loaded()
      try read(&loaded, minimumInfos: max(infoCount, 1), target: Self.firstLoad)
      changed = Set(loaded.photos.filter { photos[$0.key] != nil && photos[$0.key] != $0.value }.keys)
      adopt(loaded)
      phase = .read
    } catch {
      phase = .failed(BrowseWords.sentence(for: error))
    }
  }

  /// Read more sections when the grid is near its end: at least one, and about a screenful of photos.
  func loadMore() {
    guard infoCount < infos.count else { return }
    do {
      var loaded = Loaded(sections: sections, photos: photos, infoCount: infoCount)
      try read(&loaded, minimumInfos: infoCount + 1, target: photos.count + Self.firstLoad)
      changed = []
      adopt(loaded)
    } catch {
      phase = .failed(BrowseWords.sentence(for: error))
    }
  }

  private func adopt(_ loaded: Loaded) {
    sections = loaded.sections
    photos = loaded.photos
    infoCount = loaded.infoCount
  }

  private func read(_ loaded: inout Loaded, minimumInfos: Int, target: Int) throws {
    while loaded.infoCount < infos.count, loaded.infoCount < minimumInfos || loaded.photos.count < target {
      let info = infos[loaded.infoCount]
      loaded.infoCount += 1
      let ids = try readSection(info, into: &loaded.photos)
      if !ids.isEmpty { loaded.sections.append(GridSection(id: info.id, title: info.title, ids: ids)) }
    }
  }

  /// The photo ids of one section; a photo that already appeared in an earlier section is left out
  /// (the core's reads are separate, so a photo that moved month between two of them could show twice).
  private func readSection(_ info: SectionInfo, into found: inout [String: Photo]) throws -> [String] {
    var ids: [String] = []
    var after: String?
    repeat {
      let page = try source.page(section: info.id, after: after, limit: Self.pageSize)
      for photo in page.photos where found[photo.imageId] == nil {
        found[photo.imageId] = photo
        ids.append(photo.imageId)
      }
      after = page.next
    } while after != nil
    return ids
  }
}
