import OPPhoneCore
import SwiftUI
import UIKit

/// The photo grid for the timeline, the favourites and an album: a UIKit collection view with a compositional
/// layout and a diffable data source (UIKit scrolls thousands of tiles without a dropped frame where a lazy
/// SwiftUI grid does not), shown in SwiftUI through a view controller.
struct PhotoGrid: UIViewControllerRepresentable {
  let sections: [GridSection]
  let photos: [String: Photo]
  let changed: Set<String>
  let showsHeaders: Bool
  let loader: ImageLoader
  /// What to draw over each tile's thumbnail, and how many answers it has taken so far: a new answer redraws the tiles.
  let covers: GridCovers
  let coverRevision: Int
  let onOpen: (String) -> Void
  let onNearEnd: () -> Void
  let onRefresh: () async -> Void
  let onPictureFailed: (String) -> Void

  func makeUIViewController(context: Context) -> PhotoGridController {
    PhotoGridController(loader: loader, covers: covers, showsHeaders: showsHeaders)
  }

  func updateUIViewController(_ controller: PhotoGridController, context: Context) {
    controller.onOpen = onOpen
    controller.onNearEnd = onNearEnd
    controller.onRefresh = onRefresh
    controller.onPictureFailed = onPictureFailed
    controller.apply(sections: sections, photos: photos, changed: changed)
    controller.coversChanged(coverRevision)
  }
}

final class PhotoGridController: UIViewController, UICollectionViewDelegate {
  var onOpen: (String) -> Void = { _ in }
  var onNearEnd: () -> Void = {}
  var onRefresh: () async -> Void = {}
  var onPictureFailed: (String) -> Void = { _ in }

  private let loader: ImageLoader
  private let covers: GridCovers
  private var coverRevision = 0
  private let collection: UICollectionView
  private var photos: [String: Photo] = [:]
  private var titles: [String: String] = [:]
  private var order: [String] = []
  private var position: [String: Int] = [:]
  private var lastWindow: Range<Int> = 0..<0
  private lazy var data = makeDataSource()

  init(loader: ImageLoader, covers: GridCovers, showsHeaders: Bool) {
    self.loader = loader
    self.covers = covers
    collection = UICollectionView(frame: .zero, collectionViewLayout: Self.layout(showsHeaders: showsHeaders))
    super.init(nibName: nil, bundle: nil)
  }

  required init?(coder: NSCoder) { fatalError("PhotoGridController is made in code") }

  override func loadView() { view = collection }

  override func viewDidLoad() {
    super.viewDidLoad()
    collection.backgroundColor = .systemBackground
    collection.delegate = self
    collection.alwaysBounceVertical = true
    collection.accessibilityIdentifier = "browse.grid"
    let refresh = UIRefreshControl()
    refresh.addAction(UIAction { [weak self] _ in self?.refresh() }, for: .valueChanged)
    collection.refreshControl = refresh
    _ = data
  }

  // MARK: Layout

  private static func layout(showsHeaders: Bool) -> UICollectionViewLayout {
    UICollectionViewCompositionalLayout { _, environment in
      let width = environment.container.effectiveContentSize.width
      let columns = max(3, Int(width / 120))
      let fraction = 1 / CGFloat(columns)
      let itemSize = NSCollectionLayoutSize(
        widthDimension: .fractionalWidth(fraction), heightDimension: .fractionalHeight(1))
      let groupSize = NSCollectionLayoutSize(
        widthDimension: .fractionalWidth(1), heightDimension: .fractionalWidth(fraction))
      let group = NSCollectionLayoutGroup.horizontal(
        layoutSize: groupSize, repeatingSubitem: NSCollectionLayoutItem(layoutSize: itemSize), count: columns)
      group.interItemSpacing = .fixed(2)
      let section = NSCollectionLayoutSection(group: group)
      section.interGroupSpacing = 2
      if showsHeaders {
        let headerSize = NSCollectionLayoutSize(widthDimension: .fractionalWidth(1), heightDimension: .estimated(44))
        let header = NSCollectionLayoutBoundarySupplementaryItem(
          layoutSize: headerSize,
          elementKind: UICollectionView.elementKindSectionHeader, alignment: .top)
        header.pinToVisibleBounds = true
        section.boundarySupplementaryItems = [header]
      }
      return section
    }
  }

  // MARK: Data

  private func makeDataSource() -> UICollectionViewDiffableDataSource<String, String> {
    let tile = UICollectionView.CellRegistration<PhotoTileCell, String> { [weak self] cell, _, imageId in
      guard let self, let photo = self.photos[imageId] else { return }
      cell.show(
        photo, loader: self.loader, cover: self.covers.coverOf(imageId), onFailure: self.onPictureFailed)
    }
    typealias Source = UICollectionViewDiffableDataSource<String, String>
    let source = Source(collectionView: collection) { view, path, imageId in
      view.dequeueConfiguredReusableCell(using: tile, for: path, item: imageId)
    }
    let header = UICollectionView.SupplementaryRegistration<MonthHeaderView>(
      elementKind: UICollectionView.elementKindSectionHeader
    ) { [weak self] view, _, path in
      let section = self?.data.snapshot().sectionIdentifiers[path.section]
      view.show(section.flatMap { self?.titles[$0] } ?? "")
    }
    source.supplementaryViewProvider = { view, _, path in
      view.dequeueConfiguredReusableSupplementary(using: header, for: path)
    }
    return source
  }

  func apply(sections: [GridSection], photos: [String: Photo], changed: Set<String>) {
    self.photos = photos
    titles = Dictionary(uniqueKeysWithValues: sections.map { ($0.id, $0.title ?? "") })
    order = sections.flatMap(\.ids)
    position = Dictionary(uniqueKeysWithValues: order.enumerated().map { ($1, $0) })
    var snapshot = NSDiffableDataSourceSnapshot<String, String>()
    for section in sections {
      snapshot.appendSections([section.id])
      snapshot.appendItems(section.ids, toSection: section.id)
    }
    let redraw = changed.filter { position[$0] != nil }
    if !redraw.isEmpty { snapshot.reconfigureItems(Array(redraw)) }
    data.apply(snapshot, animatingDifferences: false)
    lastWindow = 0..<0
    updatePrefetch()
  }

  /// A new answer of the cover read: the tiles on screen are drawn again.
  func coversChanged(_ revision: Int) {
    guard revision != coverRevision else { return }
    coverRevision = revision
    var snapshot = data.snapshot()
    let visible = collection.indexPathsForVisibleItems.compactMap { data.itemIdentifier(for: $0) }
    snapshot.reconfigureItems(visible)
    data.apply(snapshot, animatingDifferences: false)
  }

  // MARK: Delegate

  func collectionView(
    _ collectionView: UICollectionView, willDisplay cell: UICollectionViewCell, forItemAt indexPath: IndexPath
  ) {
    if let imageId = data.itemIdentifier(for: indexPath) { covers.show(imageId) }
  }

  func collectionView(
    _ collectionView: UICollectionView, didEndDisplaying cell: UICollectionViewCell, forItemAt indexPath: IndexPath
  ) {
    if let imageId = data.itemIdentifier(for: indexPath) { covers.hide(imageId) }
  }

  func collectionView(_ collectionView: UICollectionView, didSelectItemAt indexPath: IndexPath) {
    if let imageId = data.itemIdentifier(for: indexPath) { onOpen(imageId) }
  }

  func scrollViewDidScroll(_ scrollView: UIScrollView) {
    updatePrefetch()
    let last = collection.indexPathsForVisibleItems.map(\.section).max() ?? 0
    if last >= collection.numberOfSections - 1 { onNearEnd() }
  }

  /// Fetch the thumbnails of the tiles on screen and one screen on each side, and no others.
  private func updatePrefetch() {
    let visible = collection.indexPathsForVisibleItems
      .compactMap { data.itemIdentifier(for: $0) }
      .compactMap { position[$0] }
    guard let low = visible.min(), let high = visible.max() else { return }
    let window = PrefetchWindow.range(visible: low...high, total: order.count)
    guard window != lastWindow else { return }
    lastWindow = window
    let ids = Array(order[window])
    let loader = loader
    Task { await loader.prefetch(ids) }
  }

  private func refresh() {
    Task {
      await onRefresh()
      collection.refreshControl?.endRefreshing()
    }
  }
}

/// One tile: the photo's ThumbHash at once, then its thumbnail from the cache or the server, and over them what the
/// server said to cover (the whole tile while that is unknown or pending).
final class PhotoTileCell: UICollectionViewCell {
  private let picture = UIImageView()
  private let cover = TileCoverView()
  private let favourite = UIImageView(image: UIImage(systemName: "heart.fill"))
  private let kind = UIImageView()
  private let duration = UILabel()
  private var loading: Task<Void, Never>?
  private var shown = ""

  override init(frame: CGRect) {
    super.init(frame: frame)
    picture.contentMode = .scaleAspectFill
    picture.clipsToBounds = true
    picture.backgroundColor = .secondarySystemBackground
    duration.font = .preferredFont(forTextStyle: .caption2)
    duration.adjustsFontForContentSizeCategory = true
    for badge in [favourite, kind] {
      badge.tintColor = .white
      badge.contentMode = .scaleAspectFit
    }
    duration.textColor = .white
    let corner = UIStackView(arrangedSubviews: [kind, duration])
    corner.spacing = 4
    for subview in [picture, cover, favourite, corner] {
      subview.translatesAutoresizingMaskIntoConstraints = false
      contentView.addSubview(subview)
    }
    NSLayoutConstraint.activate([
      picture.topAnchor.constraint(equalTo: contentView.topAnchor),
      picture.bottomAnchor.constraint(equalTo: contentView.bottomAnchor),
      picture.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
      picture.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
      cover.topAnchor.constraint(equalTo: contentView.topAnchor),
      cover.bottomAnchor.constraint(equalTo: contentView.bottomAnchor),
      cover.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
      cover.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
      favourite.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 4),
      favourite.bottomAnchor.constraint(equalTo: contentView.bottomAnchor, constant: -4),
      favourite.widthAnchor.constraint(equalToConstant: 14),
      favourite.heightAnchor.constraint(equalToConstant: 14),
      corner.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -4),
      corner.bottomAnchor.constraint(equalTo: contentView.bottomAnchor, constant: -4),
    ])
    isAccessibilityElement = true
    accessibilityTraits = .button
  }

  required init?(coder: NSCoder) { fatalError("PhotoTileCell is made in code") }

  override func prepareForReuse() {
    super.prepareForReuse()
    loading?.cancel()
    loading = nil
    picture.image = nil
  }

  func show(_ photo: Photo, loader: ImageLoader, cover: PictureCover, onFailure: @escaping (String) -> Void) {
    loading?.cancel()
    shown = photo.imageId
    self.cover.show(cover, aspect: photo.aspect)
    accessibilityLabel = photo.alt
    accessibilityIdentifier = "tile." + photo.imageId
    favourite.isHidden = !photo.favourite
    updateBadges(for: photo)
    let hit = loader.cached(photo.imageId, .thumbnail)
    picture.image = hit ?? PictureMaking.placeholder(photo.thumbhash)
    guard hit == nil else { return }
    let imageId = photo.imageId
    loading = Task { [weak self] in
      let outcome = await loader.image(imageId, kind: .thumbnail)
      guard !Task.isCancelled, self?.shown == imageId else { return }
      switch outcome {
      case .image(let image): self?.picture.image = image
      case .failed(let sentence): onFailure(sentence)
      case .gone, .skipped: break
      }
    }
  }

  private func updateBadges(for photo: Photo) {
    switch photo.media {
    case .video:
      kind.image = UIImage(systemName: "play.fill")
      duration.text = photo.durationS.map { Self.clock($0) }
    case .live:
      kind.image = UIImage(systemName: "livephoto")
      duration.text = nil
    case .photo:
      kind.image = nil
      duration.text = nil
    }
  }

  private static func clock(_ seconds: Double) -> String {
    let total = Int(seconds.rounded())
    return String(format: "%d:%02d", total / 60, total % 60)
  }
}

/// The month heading over a section of the timeline.
final class MonthHeaderView: UICollectionReusableView {
  private let label = UILabel()

  override init(frame: CGRect) {
    super.init(frame: frame)
    label.font = .preferredFont(forTextStyle: .headline)
    label.adjustsFontForContentSizeCategory = true
    label.numberOfLines = 0
    label.translatesAutoresizingMaskIntoConstraints = false
    addSubview(label)
    NSLayoutConstraint.activate([
      label.topAnchor.constraint(equalTo: topAnchor, constant: 8),
      label.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -8),
      label.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12),
      label.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
    ])
    backgroundColor = .systemBackground.withAlphaComponent(0.9)
    accessibilityTraits = .header
  }

  required init?(coder: NSCoder) { fatalError("MonthHeaderView is made in code") }

  func show(_ title: String) {
    label.text = title
    accessibilityLabel = title
    isAccessibilityElement = true
  }
}
