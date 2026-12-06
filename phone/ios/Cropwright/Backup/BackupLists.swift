@preconcurrency import OPPhoneCore
import Photos
import SwiftUI

/// The files still to back up, from the core's local queue: a thumbnail, the date and the size of each,
/// a page at a time as the list is scrolled. Nothing here asks the server.
struct LeftToBackUpList: View {
  let controller: BackupController
  @State private var items: [WaitingItem] = []
  @State private var next: String?
  @State private var loaded = false
  @State private var identifiers: [String: String] = [:]

  var body: some View {
    List {
      ForEach(items, id: \.rowID) { item in
        HStack(spacing: 12) {
          LocalThumbnail(identifier: identifiers[item.localRef])
          VStack(alignment: .leading) {
            Text(Self.kindWords(item.kind))
            Text(Self.dateWords(item.createdMs)).font(.footnote).foregroundStyle(.secondary)
          }
          Spacer()
          Text(BackupWords.size(item.size)).font(.footnote).foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("backup.left.row")
        .onAppear { if item.rowID == items.last?.rowID { loadMore() } }
      }
      if loaded && items.isEmpty {
        ContentUnavailableView("Everything is backed up", systemImage: "checkmark.icloud")
          .accessibilityIdentifier("backup.left.empty")
      }
    }
    .navigationTitle("Left to back up")
    .task {
      loadMore()
      identifiers = await controller.parts.scanner.allReferences()
    }
  }

  private func loadMore() {
    guard !loaded || next != nil, let page = controller.leftPage(after: next) else { return }
    items += page.items
    next = page.next
    loaded = true
  }

  static func kindWords(_ kind: ResourceKind) -> String {
    switch kind {
    case .photo, .alternatePhoto: return String(localized: "Photo")
    case .video: return String(localized: "Video")
    case .pairedVideo: return String(localized: "Live Photo video")
    case .fullSizePhoto, .fullSizeVideo, .adjustmentData: return String(localized: "Edit")
    }
  }

  static func dateWords(_ createdMs: Int64) -> String {
    Date(timeIntervalSince1970: TimeInterval(createdMs) / 1000).formatted(date: .abbreviated, time: .shortened)
  }
}

extension WaitingItem {
  fileprivate var rowID: String { localRef + "/" + kind.word }
}

/// The resources that keep failing, each with its reason (the server's sentence, or this app's words).
struct FailedList: View {
  let controller: BackupController

  var body: some View {
    List {
      ForEach(Array(controller.failures.enumerated()), id: \.offset) { _, failure in
        Label {
          Text(verbatim: FailureWords.sentence(of: failure))
        } icon: {
          Image(systemName: "exclamationmark.triangle").accessibilityHidden(true)
        }
        .accessibilityIdentifier("backup.failed.row")
      }
      if controller.moreFailures != nil {
        Button("Show more") { controller.loadMoreFailures() }
          .accessibilityIdentifier("backup.failures.more")
      }
      if controller.failures.isEmpty {
        ContentUnavailableView("Nothing has failed", systemImage: "checkmark.icloud")
          .accessibilityIdentifier("backup.failed.empty")
      }
    }
    .navigationTitle("Not backed up yet")
  }
}

/// The picture of a file still on this iPhone, a small one read from PhotoKit; a grey square while it loads
/// or when the photo is not here.
/// https://developer.apple.com/documentation/photos/phimagemanager/requestimage(for:targetsize:contentmode:options:resulthandler:)
private struct LocalThumbnail: View {
  let identifier: String?
  @State private var image: UIImage?

  var body: some View {
    ZStack {
      Color.secondary.opacity(0.15)
      if let image { Image(uiImage: image).resizable().scaledToFill() }
    }
    .frame(width: 44, height: 44)
    .clipShape(RoundedRectangle(cornerRadius: 6))
    .accessibilityHidden(true)
    .task(id: identifier) { image = await Self.load(identifier) }
  }

  private static func load(_ identifier: String?) async -> UIImage? {
    guard let identifier,
      let asset = PHAsset.fetchAssets(withLocalIdentifiers: [identifier], options: nil).firstObject
    else { return nil }
    let options = PHImageRequestOptions()
    options.deliveryMode = .fastFormat
    options.resizeMode = .fast
    options.isNetworkAccessAllowed = false
    return await withCheckedContinuation { continuation in
      PHImageManager.default().requestImage(
        for: asset, targetSize: CGSize(width: 132, height: 132), contentMode: .aspectFill, options: options
      ) { image, _ in continuation.resume(returning: image) }
    }
  }
}
