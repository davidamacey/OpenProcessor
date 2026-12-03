import SwiftUI

/// The photos marked with the heart, newest first.
struct FavouritesScreen: View {
  @Environment(LibraryHub.self) private var hub

  var body: some View {
    GridScreen(
      source: FavouritesSource(reader: hub.reader), title: Text("Favourites"), emptyTitle: "No favourites yet",
      emptyMessage: "Mark a photo with the heart and it appears here.")
  }
}
