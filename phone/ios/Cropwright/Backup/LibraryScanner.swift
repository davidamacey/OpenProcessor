import CoreLocation
import CryptoKit
import Foundation
@preconcurrency import OPPhoneCore
import Photos

/// How much of the photo library the person let the app read.
/// https://developer.apple.com/documentation/photos/phphotolibrary/requestauthorization(for:handler:)
enum LibraryAccess: Equatable, Sendable {
  case undetermined, denied, limited, full

  var canRead: Bool { self == .limited || self == .full }
}

/// What the person chose to back up: every photo the app may read, or the photos of some albums.
enum BackupScope: Equatable, Sendable {
  case everything
  case albums(Set<String>)
}

/// One asset of the library as the backup reads it: its identifier, its dates and the kinds of the
/// resources PhotoKit holds for it, each with the file name PhotoKit gives it (`originalFilename`).
struct LibraryAsset: Equatable, Sendable {
  let identifier: String
  let created: Date?
  let modified: Date?
  let kinds: [ResourceKind]
  var names: [ResourceKind: String] = [:]
  /// The size PhotoKit gives each resource (`PHAssetResource.dataSize`, iOS 27); a kind is left out when it gives none.
  var sizes: [ResourceKind: UInt64] = [:]
}

/// An album the person may choose to back up.
struct LibraryAlbum: Equatable, Identifiable, Sendable {
  let id: String
  let title: String
  /// PhotoKit's estimate of its photos and videos.
  let count: Int
}

/// What PhotoKit tells about an asset for its description on the server. PhotoKit has no public
/// caption and no capture time zone, so the description carries the instant, not the wall clock.
struct AssetDetails: Equatable, Sendable {
  let identifier: String
  let created: Date?
  let latitude: Double?
  let longitude: Double?
  let altitude: Double?
  let favourite: Bool
  let albums: [String]
}

/// The read side of the photo library: PhotoKit in the app, a fake in the tests and in stub mode.
protocol LibraryReader: Sendable {
  func access() -> LibraryAccess
  func requestAccess() async -> LibraryAccess
  /// Every asset of the scope.
  func assets(in scope: BackupScope) -> [LibraryAsset]
  /// How many assets the scope holds (an asset in several chosen albums counts once per album), read
  /// without making the assets, so it is cheap on a large library.
  func count(in scope: BackupScope) -> Int
  /// The assets of the scope among these identifiers; identifiers of gone assets are left out.
  func assets(withIdentifiers identifiers: Set<String>, in scope: BackupScope) -> [LibraryAsset]
  /// The identifiers of every asset of the whole library the app can see, hidden ones included (a hidden
  /// photo is not a deleted one).
  func allIdentifiers() -> [String]
  /// The favourite flag, capture time, place and album names of these assets, for the core's descriptions.
  func details(of identifiers: [String]) -> [AssetDetails]
  /// The user's albums, for the album picker.
  func albums() -> [LibraryAlbum]
}

/// A listing for the core: the resources, and which asset each reference stands for (the core keeps
/// only the reference, never the identifier).
struct Listing: Sendable {
  var resources: [LocalResource] = []
  var identifiers: [String: String] = [:]

  init(assets: [LibraryAsset]) {
    for asset in assets {
      let resources = LibraryScanner.resources(of: asset)
      guard let first = resources.first else { continue }
      identifiers[first.localRef] = asset.identifier
      self.resources += resources
    }
  }
}

/// Turns the library's assets into the core's local resources. The reference of an asset is the
/// SHA-256 of its PhotoKit identifier (what the upload's `OP-Local-Ref` carries), so the identifier
/// itself never leaves the phone.
struct LibraryScanner: Sendable {
  let reader: any LibraryReader

  /// The whole scope.
  @concurrent func scan(_ scope: BackupScope) async -> Listing {
    Listing(assets: reader.assets(in: scope))
  }

  /// What a backup of the scope would send, from the assets' resources.
  @concurrent func estimate(in scope: BackupScope) async -> ScopeEstimate {
    var estimate = ScopeEstimate(items: 0, bytes: 0, unsized: 0)
    for asset in reader.assets(in: scope) {
      estimate.items += 1
      for kind in Set(asset.kinds) {
        if let size = asset.sizes[kind] { estimate.bytes += size } else { estimate.unsized += 1 }
      }
    }
    return estimate
  }

  /// How many assets the scope holds, for the question before a large backup.
  @concurrent func count(in scope: BackupScope) async -> Int {
    reader.count(in: scope)
  }

  /// The assets of the scope among `identifiers` (the change history's inserted and updated ones).
  @concurrent func scan(_ identifiers: Set<String>, in scope: BackupScope) async -> Listing {
    identifiers.isEmpty ? Listing(assets: []) : Listing(assets: reader.assets(withIdentifiers: identifiers, in: scope))
  }

  @concurrent func albums() async -> [LibraryAlbum] {
    reader.albums()
  }

  /// The reference of every asset of the whole library.
  @concurrent func allReferences() async -> [String: String] {
    var references: [String: String] = [:]
    for identifier in reader.allIdentifiers() {
      references[Self.localRef(of: identifier)] = identifier
    }
    return references
  }

  /// When each of these assets (reference to identifier) was taken, by reference.
  @concurrent func takenDates(of assets: [String: String]) async -> [String: Date] {
    let references = Dictionary(assets.map { ($0.value, $0.key) }) { first, _ in first }
    var taken: [String: Date] = [:]
    for details in reader.details(of: Array(references.keys)) {
      if let reference = references[details.identifier], let created = details.created { taken[reference] = created }
    }
    return taken
  }

  /// The core's descriptions of these assets (identifier to reference).
  @concurrent func describe(_ assets: [String: String]) async -> [AssetDescription] {
    guard !assets.isEmpty else { return [] }
    return reader.details(of: Array(assets.keys)).compactMap { details in
      assets[details.identifier].map { Self.description(of: details, ref: $0) }
    }
  }

  static func description(of details: AssetDetails, ref: String) -> AssetDescription {
    AssetDescription(
      localRef: ref, takenLocal: nil, offsetMinutes: nil, takenUtc: details.created?.formatted(.iso8601),
      latitude: details.latitude, longitude: details.longitude, altitudeM: details.altitude,
      favourite: details.favourite, albums: details.albums, caption: nil)
  }

  static func localRef(of identifier: String) -> String {
    SHA256.hash(data: Data(identifier.utf8)).map { String(format: "%02x", $0) }.joined()
  }

  /// One resource per kind of the asset. PhotoKit gives no size before iOS 27, so none is sent: the
  /// core records the size it reads when it hashes the file.
  static func resources(of asset: LibraryAsset) -> [LocalResource] {
    let ref = localRef(of: asset.identifier)
    let modified = milliseconds(asset.modified ?? asset.created)
    let created = milliseconds(asset.created ?? asset.modified)
    var seen: [ResourceKind] = []
    for kind in asset.kinds where !seen.contains(kind) {
      seen.append(kind)
    }
    return seen.map {
      LocalResource(
        localRef: ref, kind: $0, modifiedMs: modified, size: nil, createdMs: created,
        originalName: asset.names[$0].flatMap { $0.isEmpty ? nil : $0 })
    }
  }

  static func milliseconds(_ date: Date?) -> Int64 {
    guard let date else { return 0 }
    return Int64((date.timeIntervalSince1970 * 1000).rounded())
  }
}

extension ResourceKind {
  /// The resource kinds the backup keeps; every other PhotoKit resource type (a proxy, an adjustment
  /// base, the render of a Live Photo's clip) is left on the phone.
  /// https://developer.apple.com/documentation/photos/phassetresourcetype
  init?(photoKit type: PHAssetResourceType) {
    switch type {
    case .photo: self = .photo
    case .video: self = .video
    case .pairedVideo: self = .pairedVideo
    case .fullSizePhoto: self = .fullSizePhoto
    case .fullSizeVideo: self = .fullSizeVideo
    case .adjustmentData: self = .adjustmentData
    case .alternatePhoto: self = .alternatePhoto
    default: return nil
    }
  }
}

/// PhotoKit behind the backup's protocols (this file reads, `ChangeHistory.swift` and
/// `ResourceExporter.swift` add the rest). Read with full or limited access, PhotoKit returns only
/// the assets the person allowed.
/// https://developer.apple.com/documentation/photos/phassetresource
struct PhotoKitLibrary: LibraryReader {
  func access() -> LibraryAccess {
    Self.access(PHPhotoLibrary.authorizationStatus(for: .readWrite))
  }

  func requestAccess() async -> LibraryAccess {
    Self.access(await PHPhotoLibrary.requestAuthorization(for: .readWrite))
  }

  static func access(_ status: PHAuthorizationStatus) -> LibraryAccess {
    switch status {
    case .authorized: return .full
    case .limited: return .limited
    case .notDetermined: return .undetermined
    case .denied, .restricted: return .denied
    @unknown default: return .denied
    }
  }

  /// The version of what a listing of the library holds (`backupFetchOptions` and the resource kinds). Raise it when
  /// either changes: the change history says nothing of assets that were always there, so a phone that saved its token
  /// under other rules reads the whole library once. 1 was 0.7.0, without hidden photos and unpicked burst frames.
  static let listingRules = 2

  /// What a backup reads. PhotoKit's default fetch leaves out hidden assets and every burst frame but the
  /// picked one, so an album would list fewer files than it holds; a backup keeps them all.
  /// https://developer.apple.com/documentation/photos/phfetchoptions/includehiddenassets
  /// https://developer.apple.com/documentation/photos/phfetchoptions/includeallburstassets
  static func backupFetchOptions() -> PHFetchOptions {
    let options = PHFetchOptions()
    options.includeHiddenAssets = true
    options.includeAllBurstAssets = true
    return options
  }

  func assets(in scope: BackupScope) -> [LibraryAsset] {
    collect(scope, options: Self.backupFetchOptions())
  }

  func count(in scope: BackupScope) -> Int {
    switch scope {
    case .everything:
      return PHAsset.fetchAssets(with: Self.backupFetchOptions()).count
    case .albums(let albums):
      var total = 0
      let collections = PHAssetCollection.fetchAssetCollections(withLocalIdentifiers: Array(albums), options: nil)
      collections.enumerateObjects { collection, _, _ in
        total += PHAsset.fetchAssets(in: collection, options: Self.backupFetchOptions()).count
      }
      return total
    }
  }

  func assets(withIdentifiers identifiers: Set<String>, in scope: BackupScope) -> [LibraryAsset] {
    let options = Self.backupFetchOptions()
    options.predicate = NSPredicate(format: "localIdentifier IN %@", Array(identifiers))
    return collect(scope, options: options)
  }

  func allIdentifiers() -> [String] {
    var identifiers: [String] = []
    PHAsset.fetchAssets(with: Self.backupFetchOptions()).enumerateObjects { asset, _, _ in
      identifiers.append(asset.localIdentifier)
    }
    return identifiers
  }

  func details(of identifiers: [String]) -> [AssetDetails] {
    var found: [AssetDetails] = []
    let fetched = PHAsset.fetchAssets(withLocalIdentifiers: identifiers, options: Self.backupFetchOptions())
    fetched.enumerateObjects { asset, _, _ in
      var albums: [String] = []
      let containing = PHAssetCollection.fetchAssetCollectionsContaining(asset, with: .album, options: nil)
      containing.enumerateObjects { album, _, _ in
        if let title = album.localizedTitle { albums.append(title) }
      }
      let location = asset.location
      found.append(
        AssetDetails(
          identifier: asset.localIdentifier, created: asset.creationDate,
          latitude: location?.coordinate.latitude, longitude: location?.coordinate.longitude,
          altitude: location?.altitude, favourite: asset.isFavorite, albums: albums))
    }
    return found
  }

  func albums() -> [LibraryAlbum] {
    var found: [LibraryAlbum] = []
    let collections = PHAssetCollection.fetchAssetCollections(with: .album, subtype: .any, options: nil)
    collections.enumerateObjects { album, _, _ in
      // The exact count of what a backup of the album reads, not PhotoKit's estimate (which may be unknown).
      let count = PHAsset.fetchAssets(in: album, options: Self.backupFetchOptions()).count
      found.append(LibraryAlbum(id: album.localIdentifier, title: album.localizedTitle ?? "", count: count))
    }
    return found.sorted { $0.title.localizedStandardCompare($1.title) == .orderedAscending }
  }

  private func collect(_ scope: BackupScope, options: PHFetchOptions?) -> [LibraryAsset] {
    var found: [LibraryAsset] = []
    var seen = Set<String>()
    let take: (PHAsset, Int, UnsafeMutablePointer<ObjCBool>) -> Void = { asset, _, _ in
      guard seen.insert(asset.localIdentifier).inserted else { return }
      found.append(Self.asset(asset))
    }
    switch scope {
    case .everything:
      PHAsset.fetchAssets(with: options).enumerateObjects(take)
    case .albums(let albums):
      let collections = PHAssetCollection.fetchAssetCollections(withLocalIdentifiers: Array(albums), options: nil)
      collections.enumerateObjects { collection, _, _ in
        PHAsset.fetchAssets(in: collection, options: options).enumerateObjects(take)
      }
    }
    return found
  }

  /// The resource's size in bytes where PhotoKit says (iOS 27); `nil` is unknown, not zero.
  /// https://developer.apple.com/documentation/photos/phassetresource
  private static func size(of resource: PHAssetResource) -> UInt64? {
    guard #available(iOS 27, *), let bytes = resource.dataSize, bytes > 0 else { return nil }
    return UInt64(bytes)
  }

  static func asset(_ asset: PHAsset) -> LibraryAsset {
    var kinds: [ResourceKind] = []
    var names: [ResourceKind: String] = [:]
    var sizes: [ResourceKind: UInt64] = [:]
    for resource in PHAssetResource.assetResources(for: asset) {
      guard let kind = ResourceKind(photoKit: resource.type) else { continue }
      kinds.append(kind)
      if names[kind] == nil { names[kind] = resource.originalFilename }
      if sizes[kind] == nil, let size = Self.size(of: resource) { sizes[kind] = size }
    }
    return LibraryAsset(
      identifier: asset.localIdentifier, created: asset.creationDate, modified: asset.modificationDate, kinds: kinds,
      names: names, sizes: sizes)
  }
}
