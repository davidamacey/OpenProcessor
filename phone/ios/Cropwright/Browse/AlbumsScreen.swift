import OPPhoneCore
import SwiftUI
import UIKit

/// The favourites and the albums of the library.
struct AlbumsScreen: View {
  @Environment(LibraryHub.self) private var hub
  @State private var albums: [Album] = []
  @State private var sharedAlbums: [SharedAlbum] = []
  @State private var readFailure: String?
  @State private var sharedFailure: String?

  private var state: ContentState {
    if let readFailure { return .failed(readFailure) }
    return hub.state(isEmpty: albums.isEmpty)
  }

  var body: some View {
    List {
      Section {
        NavigationLink {
          FavouritesScreen()
        } label: {
          Label("Favourites", systemImage: "heart")
        }
        .accessibilityIdentifier("albums.favourites")
      }
      Section("Albums") { albumRows }
      if sharedFailure != nil || !sharedAlbums.isEmpty {
        Section("Shared with you") { sharedRows }
      }
    }
    .navigationTitle("Albums")
    .refreshable { await hub.refresh() }
    .task {
      reload()
      await hub.refreshIfNeeded()
    }
    .onChange(of: hub.version) { reload() }
  }

  @ViewBuilder private var albumRows: some View {
    switch state {
    case .loading:
      ProgressView {
        Text("Reading your library")
      }
    case .failed(let sentence):
      Text(verbatim: sentence)
      Button("Try again") { Task { await hub.refresh() } }
        .accessibilityIdentifier("browse.retry")
    case .empty:
      Text("No albums yet. Albums made in your library appear here.")
        .foregroundStyle(.secondary)
    case .full:
      ForEach(albums, id: \.albumId) { album in
        NavigationLink {
          AlbumScreen(album: album)
        } label: {
          AlbumRow(album: album)
        }
        .accessibilityIdentifier("album.row." + album.albumId)
      }
    }
  }

  /// A read that failed says so and keeps what was read before.
  @ViewBuilder private var sharedRows: some View {
    if let sharedFailure {
      Text(verbatim: sharedFailure).accessibilityIdentifier("shared.failure")
      Button("Try again") { reloadShared() }
        .accessibilityIdentifier("shared.retry")
    }
    SharedAlbumRows(albums: sharedAlbums)
  }

  private func reloadShared() {
    do {
      sharedAlbums = try SharedLists.albums(hub.sharedReader)
      sharedFailure = nil
    } catch {
      sharedFailure = BrowseWords.sentence(for: error)
    }
  }

  private func reload() {
    reloadShared()
    var found: [Album] = []
    var after: String?
    do {
      repeat {
        let page = try hub.reader.albumsPage(after: after, limit: 500)
        found += page.albums
        after = page.next
      } while after != nil
      albums = found
      readFailure = nil
    } catch {
      readFailure = BrowseWords.sentence(for: error)
    }
  }
}

private struct AlbumRow: View {
  let album: Album

  var body: some View {
    HStack(spacing: 12) {
      PhotoThumb(imageId: album.coverImageId)
      VStack(alignment: .leading) {
        Text(verbatim: album.name)
        Text("\(album.count) photos").font(.footnote).foregroundStyle(.secondary)
      }
    }
    .accessibilityElement(children: .combine)
  }
}

/// A small thumbnail for a list row: the picture when the photo is held, else a plain stand-in, with what the server
/// said to cover drawn over it (the whole thumbnail while that is unknown or pending).
struct PhotoThumb: View {
  @Environment(LibraryHub.self) private var hub
  @State private var image: UIImage?
  let imageId: String?

  var body: some View {
    CoveredPicture(cover: cover, aspect: aspect, image: image, fill: true) {
      ZStack {
        Color(.secondarySystemBackground)
        if let image {
          Image(uiImage: image).resizable().scaledToFill()
        } else {
          Image(systemName: "photo").foregroundStyle(.secondary)
        }
      }
    }
    .frame(width: 56, height: 56)
    .clipShape(RoundedRectangle(cornerRadius: 8))
    .accessibilityHidden(true)
    .onAppear { if let imageId { hub.covers.show(imageId) } }
    .onDisappear { if let imageId { hub.covers.hide(imageId) } }
    .task(id: imageId) {
      guard let imageId else { return }
      if case .image(let loaded) = await hub.loader.image(imageId, kind: .thumbnail) { image = loaded }
    }
  }

  private var cover: PictureCover { imageId.map { hub.covers.coverOf($0) } ?? .unknown }

  private var aspect: Double { imageId.flatMap { try? hub.reader.photo(imageId: $0)?.aspect } ?? 0 }
}
