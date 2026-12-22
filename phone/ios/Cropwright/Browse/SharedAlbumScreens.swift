import OPPhoneCore
import SwiftUI

/// The albums other people share with the person, as the Albums list shows them. Read-only: a row opens the
/// album, and nothing here marks, moves or deletes a photo.
struct SharedAlbumRows: View {
  let albums: [SharedAlbum]

  var body: some View {
    ForEach(albums, id: \.rowId) { album in
      NavigationLink {
        SharedAlbumScreen(album: album)
      } label: {
        SharedAlbumRow(album: album)
      }
      .accessibilityIdentifier("shared.row." + album.albumId)
    }
  }
}

extension SharedAlbum {
  /// One album id belongs to one library, so an album is named by its share too.
  var rowId: String { shareId + "/" + albumId }
}

private struct SharedAlbumRow: View {
  @Environment(LibraryHub.self) private var hub
  @State private var image: UIImage?
  let album: SharedAlbum

  var body: some View {
    HStack(spacing: 12) {
      ZStack {
        Color(.secondarySystemBackground)
        if let image {
          Image(uiImage: image).resizable().scaledToFill()
        } else {
          Image(systemName: "photo").foregroundStyle(.secondary)
        }
      }
      .frame(width: 56, height: 56)
      .clipShape(RoundedRectangle(cornerRadius: 8))
      .accessibilityHidden(true)
      VStack(alignment: .leading) {
        Text(verbatim: album.name)
        Text(subtitle).font(.footnote).foregroundStyle(.secondary)
      }
    }
    .accessibilityElement(children: .combine)
    .task(id: album.coverImageId) {
      guard let cover = album.coverImageId else { return }
      if case .image(let loaded) = await hub.sharedLoader.image(
        shareId: album.shareId, imageId: cover, kind: .thumbnail)
      {
        image = loaded
      }
    }
  }

  private var subtitle: String {
    guard let name = album.sharedBy, !name.isEmpty else { return String(localized: "\(album.count) photos") }
    return String(localized: "\(album.count) photos, shared by \(name)")
  }
}

/// The photos of one shared album, in the album's own order, with the fields the share lets out.
struct SharedAlbumScreen: View {
  @Environment(LibraryHub.self) private var hub
  @Environment(\.dismiss) private var dismiss
  @State private var photos: [SharedPhoto] = []
  @State private var opened: OpenedPhoto?
  @State private var readFailure: String?
  let album: SharedAlbum

  private let columns = [GridItem(.adaptive(minimum: 100), spacing: 2)]

  var body: some View {
    content
      .navigationTitle(Text(verbatim: album.name))
      .navigationBarTitleDisplayMode(.inline)
      .task { reload() }
      .onChange(of: hub.version) {
        reload()
        if !holdsAlbum { dismiss() }
      }
      .fullScreenCover(item: $opened) { photo in
        SharedViewerScreen(hub: hub, album: album, photos: photos, start: photo.id)
      }
  }

  /// A read that fails is not taken as "gone": nothing is dropped on an error.
  private var holdsAlbum: Bool {
    do {
      return try hub.sharedReader.album(shareId: album.shareId, albumId: album.albumId) != nil
    } catch {
      return true
    }
  }

  @ViewBuilder private var content: some View {
    if let readFailure {
      ContentUnavailableView {
        Label("Could not read your library", systemImage: "exclamationmark.triangle")
      } description: {
        Text(verbatim: readFailure).accessibilityIdentifier("shared.album.failure")
      } actions: {
        Button("Try again") { reload() }
          .accessibilityIdentifier("shared.album.retry")
      }
    } else if photos.isEmpty {
      ContentUnavailableView {
        Label("No photos in this album", systemImage: "photo.on.rectangle")
      } description: {
        Text("Photos shared in this album appear here.")
      }
    } else {
      ScrollView {
        LazyVGrid(columns: columns, spacing: 2) {
          ForEach(photos, id: \.imageId) { photo in
            SharedTile(photo: photo, album: album) { opened = OpenedPhoto(id: photo.imageId) }
          }
        }
        if let name = album.sharedBy, !name.isEmpty {
          Text("Shared by \(name)").font(.footnote).foregroundStyle(.secondary).padding()
        }
      }
    }
  }

  private func reload() {
    do {
      photos = try SharedLists.photos(hub.sharedReader, of: album)
      readFailure = nil
    } catch {
      readFailure = BrowseWords.sentence(for: error)
    }
  }
}

private struct SharedTile: View {
  @Environment(LibraryHub.self) private var hub
  @State private var image: UIImage?
  let photo: SharedPhoto
  let album: SharedAlbum
  let onOpen: () -> Void

  var body: some View {
    Button(action: onOpen) {
      ZStack {
        Color(.secondarySystemBackground)
        if let image {
          Image(uiImage: image).resizable().scaledToFill()
        } else if let held = PictureMaking.placeholder(photo.thumbhash) {
          Image(uiImage: held).resizable().scaledToFill()
        }
      }
      .aspectRatio(1, contentMode: .fit)
      .clipped()
    }
    .buttonStyle(.plain)
    .accessibilityLabel(Text(verbatim: photo.alt))
    .accessibilityIdentifier("shared.tile." + photo.imageId)
    .task(id: photo.imageId) {
      if case .image(let loaded) = await hub.sharedLoader.image(
        shareId: album.shareId, imageId: photo.imageId, kind: .thumbnail)
      {
        image = loaded
      }
    }
  }
}
