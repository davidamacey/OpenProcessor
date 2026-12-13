import Foundation

/// Stub mode's library: three photos (a still, a Live Photo, an edited photo) in two albums, or none in
/// the empty scenario; its access comes from `-stub-photos full|limited|denied|undetermined`, and
/// `-stub-delay` holds each listing so the loading state can be looked at.
struct StubLibrary: LibraryReader {
  let assets: [LibraryAsset]
  let granted: LibraryAccess
  let delay: TimeInterval
  /// What the person deleted through the stub's `LibraryDeleter`; the listings leave it out.
  let removed = StubRemovals()

  static let albumMembers = ["stub-album-trips": ["stub-1", "stub-2"], "stub-album-garden": ["stub-3"]]
  static let albumTitles = ["stub-album-trips": "Trips", "stub-album-garden": "Garden"]

  init(stub: StubLaunch, arguments: [String]) {
    let day = Date(timeIntervalSince1970: 1_780_000_000)
    assets =
      stub.scenario == .empty
      ? []
      : [
        LibraryAsset(
          identifier: "stub-1", created: day, modified: day, kinds: [.photo], sizes: [.photo: 2_400_000]),
        // The clip's size is not known, as for an original that is only in iCloud.
        LibraryAsset(
          identifier: "stub-2", created: day, modified: day, kinds: [.photo, .pairedVideo],
          sizes: [.photo: 3_100_000]),
        LibraryAsset(
          identifier: "stub-3", created: day, modified: day, kinds: [.photo, .fullSizePhoto, .adjustmentData],
          sizes: [.photo: 2_000_000, .fullSizePhoto: 2_200_000, .adjustmentData: 4_000]),
      ]
    switch StubLaunch.value(of: "-stub-photos", in: arguments) {
    case "limited": granted = .limited
    case "denied": granted = .denied
    case "undetermined": granted = .undetermined
    default: granted = .full
    }
    delay = stub.delay
  }

  func access() -> LibraryAccess { granted }

  func requestAccess() async -> LibraryAccess { granted }

  func assets(in scope: BackupScope) -> [LibraryAsset] {
    if delay > 0 { Thread.sleep(forTimeInterval: delay) }
    let present = assets.filter { !removed.contains($0.identifier) }
    guard case .albums(let chosen) = scope else { return present }
    let members = Set(chosen.flatMap { Self.albumMembers[$0] ?? [] })
    return present.filter { members.contains($0.identifier) }
  }

  func count(in scope: BackupScope) -> Int { assets(in: scope).count }

  func assets(withIdentifiers identifiers: Set<String>, in scope: BackupScope) -> [LibraryAsset] {
    assets(in: scope).filter { identifiers.contains($0.identifier) }
  }

  func allIdentifiers() -> [String] { assets.map(\.identifier).filter { !removed.contains($0) } }

  func details(of identifiers: [String]) -> [AssetDetails] {
    assets.filter { identifiers.contains($0.identifier) }.map { asset in
      AssetDetails(
        identifier: asset.identifier, created: asset.created, latitude: nil, longitude: nil, altitude: nil,
        favourite: false, albums: Self.titles(of: asset.identifier))
    }
  }

  static func titles(of identifier: String) -> [String] {
    albumMembers.filter { $0.value.contains(identifier) }.keys.sorted().compactMap { albumTitles[$0] }
  }

  func albums() -> [LibraryAlbum] {
    guard !assets.isEmpty else { return [] }
    return Self.albumMembers.keys.sorted().map {
      LibraryAlbum(id: $0, title: Self.albumTitles[$0] ?? $0, count: Self.albumMembers[$0]?.count ?? 0)
    }
  }
}
