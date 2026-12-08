import SwiftUI

/// The whole library by month, newest first.
struct TimelineScreen: View {
  @Environment(LibraryHub.self) private var hub

  var body: some View {
    GridScreen(
      source: TimelineSource(reader: hub.reader), title: Text("Photos"), emptyTitle: "No photos yet",
      emptyMessage: "Your library has no photos yet. Photos backed up from your iPhone appear here.",
      showsHeaders: true)
  }
}
