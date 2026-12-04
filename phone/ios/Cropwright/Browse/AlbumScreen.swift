import OPPhoneCore
import SwiftUI

/// The photos of one album, in the order the server served them.
struct AlbumScreen: View {
  @Environment(LibraryHub.self) private var hub
  @Environment(\.dismiss) private var dismiss
  let album: Album

  var body: some View {
    let screen = GridScreen(
      source: AlbumSource(reader: hub.reader, albumId: album.albumId), title: Text(verbatim: album.name),
      emptyTitle: "No photos in this album", emptyMessage: "Photos added to this album appear here.")
    screen.onChange(of: hub.version) {
      if !hub.holdsAlbum(album.albumId) { dismiss() }
    }
  }
}
