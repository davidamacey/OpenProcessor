import OPPhoneCore
import Observation
import SwiftUI

/// What the browse screens read from the phone's copy of the library: the core's `Browse`, or a stand-in
/// in a test or in stub mode with many tiles.
protocol LibraryReading: Sendable {
  func months() throws -> [MonthCount]
  func timelinePage(month: String, after: String?, limit: UInt32) throws -> PhotoPage
  func favouritesPage(after: String?, limit: UInt32) throws -> PhotoPage
  func albumsPage(after: String?, limit: UInt32) throws -> AlbumPage
  func album(albumId: String) throws -> Album?
  func albumPage(albumId: String, after: String?, limit: UInt32) throws -> PhotoPage
  func photo(imageId: String) throws -> Photo?
}

extension Browse: LibraryReading {}

/// Where thumbnails and previews come from: the core's picture cache.
protocol PictureSource: Sendable {
  func picture(imageId: String, kind: PictureKind, cancel: CancelToken) async throws -> String
}

extension Cache: PictureSource {}

/// The words of a failed browse call: the core's offline failure becomes the app's own sentence, every
/// other failure keeps the sentence the core or the server gave.
@MainActor
enum BrowseWords {
  static func sentence(for error: Error) -> String {
    if let failure = error as? PhoneError, case .Offline = failure {
      return String(localized: "You are offline. Photos you opened before are still here.")
    }
    return AppModel.sentence(for: error)
  }
}

/// Hears the core's changes on whatever thread made them.
private final class ChangeRelay: StoreObserver, Sendable {
  let handler: @Sendable (StoreChange) -> Void

  init(handler: @escaping @Sendable (StoreChange) -> Void) { self.handler = handler }

  func storeChanged(change: StoreChange) { handler(change) }
}

/// What a screen shows for a list of photos, from the library's sync and what the store holds.
enum ContentState: Equatable {
  case loading
  case failed(String)
  case empty
  case full
}

/// The one open library of the browse screens: the core's reads, the sync, the picture loader and the
/// change signal. `version` goes up with every change the core reports, so a screen reads again.
@MainActor
@Observable
final class LibraryHub {
  enum SyncState: Equatable {
    case idle
    case syncing
    case failed(String)
  }

  let browse: Browse
  let reader: LibraryReading
  let loader: ImageLoader
  /// What to draw over the thumbnails of every grid and list row: asked of the core for the cells on screen.
  let covers: GridCovers
  /// The albums other people share with the person (read-only), their pictures, and the person's own copy of a
  /// photo for the viewer.
  let sharedReader: SharedReading
  let sharedLoader: SharedImageLoader
  let ownCopy: any OwnCopyReading
  private(set) var version: UInt64
  private(set) var syncState: SyncState = .idle
  private(set) var attempted = false
  private var refreshAgain = false
  private let engine: SyncEngine
  private let pause: () async -> Void
  private let cancel = CancelToken()
  @ObservationIgnored private var relay: ChangeRelay?

  init(
    core: Core, reader: LibraryReading? = nil, pictures: PictureSource? = nil, shared: (any SharedSource)? = nil,
    ownCopy: (any OwnCopyReading)? = nil, covers: (any CoverSource)? = nil, pause: @escaping () async -> Void = {}
  ) {
    let browse = core.browse()
    let source: LibraryReading = reader ?? browse
    let sharedSource: any SharedSource = shared ?? core.sharedAlbums()
    self.browse = browse
    self.reader = source
    loader = ImageLoader(reader: source, pictures: pictures ?? core.cache())
    self.covers = GridCovers(source: covers ?? browse)
    sharedReader = sharedSource
    sharedLoader = SharedImageLoader(pictures: sharedSource)
    self.ownCopy =
      ownCopy
      ?? OwnCopy.current(
        backup: core.backup(), references: ReferenceIndex(scanner: LibraryScanner(reader: PhotoKitLibrary())))
    engine = core.syncEngine()
    version = browse.version()
    self.pause = pause
    let relay = ChangeRelay { [weak self] change in
      Task { @MainActor in self?.apply(change) }
    }
    self.relay = relay
    browse.setObserver(observer: relay)
  }

  private func apply(_ change: StoreChange) {
    version = max(version, change.version)
    covers.storeChanged()
    let forgotten = change.withdrawn
    let everything = change.reset
    let loader = loader
    let sharedLoader = sharedLoader
    Task {
      await loader.forget(forgotten, everything: everything)
      await sharedLoader.forget(forgotten)
    }
  }

  /// Read the feed to its end. A failure keeps what the phone holds and says why. A read asked for while one runs
  /// makes it read once more when it ends, since that one may have started before what the asker knows of.
  func refresh() async {
    guard syncState != .syncing else {
      refreshAgain = true
      return
    }
    repeat {
      refreshAgain = false
      syncState = .syncing
      await pause()
      do {
        _ = try await engine.sync(cancel: cancel)
        syncState = .idle
      } catch {
        syncState = .failed(BrowseWords.sentence(for: error))
      }
      attempted = true
    } while refreshAgain
  }

  /// The first read of the feed when a screen appears.
  func refreshIfNeeded() async {
    if !attempted { await refresh() }
  }

  /// Stub mode: forget the library as a server that withdrew everything would make the core do.
  func withdrawEverything() async {
    try? await engine.reset(cancel: cancel)
  }

  /// What a list shows: its photos if it has any, else why it has none.
  func state(isEmpty: Bool) -> ContentState {
    guard isEmpty else { return .full }
    if syncState == .syncing { return .loading }
    if case .failed(let sentence) = syncState { return .failed(sentence) }
    return attempted ? .empty : .loading
  }

  /// Whether the store still holds the photo. A read that fails is not taken as "gone": nothing is dropped
  /// on an error.
  func holdsPhoto(_ imageId: String) -> Bool {
    do { return try reader.photo(imageId: imageId) != nil } catch { return true }
  }

  func holdsAlbum(_ albumId: String) -> Bool {
    do { return try reader.album(albumId: albumId) != nil } catch { return true }
  }

  /// The note over a list that has photos while the last read of the feed failed.
  var syncNote: String? {
    if case .failed(let sentence) = syncState { return sentence }
    return nil
  }
}

/// Opens the hub of the signed-in library once, for the tabs below it.
struct LibraryScope<Content: View>: View {
  @Environment(AppModel.self) private var model
  @State private var holder = HubHolder()
  let content: Content

  init(@ViewBuilder content: () -> Content) { self.content = content() }

  var body: some View {
    if let core = model.core {
      let hub = holder.hub(for: core, model: model)
      content.environment(hub).modifier(FeedRefresh(hub: hub))
    }
  }
}

/// Reads the feed again when the app comes to the foreground and when the backup says the server may hold new
/// photos (a pass ended, an upload was accepted), so the Photos tab needs no pull. iOS keeps no stream open in the
/// background, so the foreground is where a change made meanwhile is picked up.
private struct FeedRefresh: ViewModifier {
  let hub: LibraryHub
  @Environment(\.scenePhase) private var scenePhase

  func body(content: Content) -> some View {
    content
      .onChange(of: scenePhase) { _, phase in
        if phase == .active { Task { await hub.refresh() } }
      }
      .onChange(of: BackupCenter.shared.controller?.libraryTick) {
        Task { await hub.refresh() }
      }
  }
}

/// Makes the hub the first time it is asked for.
@MainActor
final class HubHolder {
  private var made: LibraryHub?

  func hub(for core: Core, model: AppModel) -> LibraryHub {
    if let made { return made }
    let arguments = ProcessInfo.processInfo.arguments
    let environment = model.environment
    let tiles = StubLaunch.value(of: "-stub-tiles", in: arguments).flatMap(Int.init)
    let synthetic = tiles.map { SyntheticLibrary(photoCount: $0) }
    let failing = environment.stub != nil && arguments.contains("-stub-shared-failing")
    let hub = LibraryHub(
      core: core, reader: synthetic, pictures: synthetic.map { _ in SyntheticPictures() },
      shared: failing ? FailingOnceShared(core.sharedAlbums()) : nil, pause: { await environment.pause() })
    made = hub
    if let seconds = StubLaunch.value(of: "-stub-withdraw-after", in: arguments).flatMap(Double.init) {
      Task {
        try? await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
        await hub.withdrawEverything()
      }
    }
    return hub
  }
}
